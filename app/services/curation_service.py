"""Service inferensi Model 1 (Vendor Curation).

Kontrak docs/02: status kurasi selalu terikat pada ``(vendor_id, category)``.
Model 1 adalah pipeline teks (TF-IDF word + char -> LogisticRegression) dengan
kelas ``0`` (INVALID), ``50`` (UNCERTAIN), ``100`` (VALID).
"""

from datetime import datetime, timezone
from typing import Any, Mapping

from app.models.model_loader import ModelLoader, model_loader
from app.schemas.curation import CurationFeatureInput, CurationResult
from app.schemas.enums import CurationStatus

# Pemetaan kelas artefak -> status sistem.
CLASS_TO_STATUS: dict[int, CurationStatus] = {
    0: CurationStatus.INVALID,
    50: CurationStatus.UNCERTAIN,
    100: CurationStatus.VALID,
}
EXTERNAL_RULE_VERSION = "external-rule-v1"
UNKNOWN_TOKEN = "unknown"


def build_curation_text(features: CurationFeatureInput) -> str:
    """Bentuk teks yang sama dengan saat training Model 1.

    Template: ``Produk training: <keyword> Tipe toko: <tipe_toko> Nama toko: <nama_toko>``.
    """
    keyword = (features.keyword or UNKNOWN_TOKEN).strip()
    tipe_toko = (features.tipe_toko or UNKNOWN_TOKEN).strip()
    nama_toko = (features.nama_toko or UNKNOWN_TOKEN).strip()
    return (
        f"Produk training: {keyword} "
        f"Tipe toko: {tipe_toko} "
        f"Nama toko: {nama_toko}"
    )


class CurationService:
    """Menjalankan Model 1 dan memetakan output ke ``CurationStatus``."""

    def __init__(self, loader: ModelLoader | None = None) -> None:
        self._loader = loader or model_loader

    @property
    def model_version(self) -> str:
        return self._loader.version

    def evaluate(
        self,
        *,
        vendor_id: str,
        category: str,
        features: CurationFeatureInput | Mapping[str, Any],
    ) -> CurationResult:
        """Klasifikasikan kelayakan pasangan ``(vendor, category)``."""
        if not vendor_id:
            raise ValueError("vendor_id wajib diisi")
        if not category:
            raise ValueError("category wajib diisi")

        parsed = (
            features
            if isinstance(features, CurationFeatureInput)
            else CurationFeatureInput.model_validate(features)
        )

        # Kandidat eksternal tanpa atribut teks inti memakai aturan deterministik.
        if parsed.source == "google_places" and self._missing_core_text(parsed):
            status, confidence = self._external_rule(parsed, category)
            return CurationResult(
                vendor_id=vendor_id,
                category=category,
                status=status,
                confidence=confidence,
                model_version=EXTERNAL_RULE_VERSION,
                evaluated_at=datetime.now(timezone.utc),
            )

        model = self._loader.curation  # raises ModelNotLoadedError bila gagal
        text = build_curation_text(parsed)
        probabilities = model.predict_proba([text])[0]
        classes = [int(c) for c in model.classes_]
        best_index = max(range(len(probabilities)), key=lambda i: float(probabilities[i]))
        predicted_class = classes[best_index]
        confidence = round(float(probabilities[best_index]), 6)

        return CurationResult(
            vendor_id=vendor_id,
            category=category,
            status=CLASS_TO_STATUS[predicted_class],
            confidence=confidence,
            model_version=self.model_version,
            evaluated_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def _missing_core_text(features: CurationFeatureInput) -> bool:
        return not any(
            value and str(value).strip()
            for value in (features.keyword, features.tipe_toko, features.nama_toko)
        )

    @staticmethod
    def _external_rule(
        features: CurationFeatureInput, category: str
    ) -> tuple[CurationStatus, float]:
        """Aturan pre-kurasi kandidat Google Places tanpa teks inti.

        VALID hanya bila bisnis OPERATIONAL dan kategori cocok dengan nama/tipe
        Google Places. Selain itu UNCERTAIN agar tidak otomatis masuk ranking.
        """
        operational = (features.business_status or "").upper() == "OPERATIONAL"
        haystack = " ".join(
            [features.nama_toko or "", *(features.types or [])]
        ).lower()
        category_match = bool(category) and category.lower() in haystack
        if operational and category_match:
            return CurationStatus.VALID, 0.5
        return CurationStatus.UNCERTAIN, 0.5


def curation_feature_from_vendor(vendor: Mapping[str, Any], category: str) -> CurationFeatureInput:
    """Ambil fitur Model 1 dari dokumen ``VendorSchema``/MongoDB.

    Vendor internal selalu punya konteks kategori dari request bila ``keyword``
    dokumen kosong. Kandidat Google Places dibiarkan apa adanya: bila atribut
    teks inti tidak tersedia sama sekali, service memakai ``external-rule-v1``.
    """
    source = vendor.get("source", "internal_db")
    keyword = vendor.get("keyword")
    if not keyword and source != "google_places":
        keyword = category
    return CurationFeatureInput(
        keyword=keyword or None,
        tipe_toko=vendor.get("tipe_toko") or None,
        nama_toko=vendor.get("nama_toko") or None,
        source=source,
        business_status=vendor.get("business_status"),
        types=list(vendor.get("types") or []),
    )
