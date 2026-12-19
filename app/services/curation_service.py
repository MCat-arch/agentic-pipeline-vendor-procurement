"""Service inferensi Model 1 (Vendor Curation).

Kontrak docs/02: status kurasi selalu terikat pada ``(vendor_id, category)``.
Logika mengikuti fungsi data engineering ``classify_vendors``:

1. Guardrail deterministik: nama kosong, toko tutup permanen, jarak di luar
   radius maksimum (default 36 km), blacklist nama/tipe, dan keyword yang
   didukung (``handuk``/``sarung``/``kardus``).
2. Prediksi pipeline teks ``firaza_vendor_classifier.joblib`` per keyword.
   Kelas ``0``/``50``/``100`` dipetakan ke skor ``0.0``/``0.5``/``1.0``;
   untuk beberapa keyword dipilih skor tertinggi.
"""

import re
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from app.models.model_loader import ModelLoader, model_loader
from app.schemas.curation import CurationFeatureInput, CurationResult
from app.schemas.enums import CurationStatus
from app.utils.distance import haversine_km

# Pemetaan kelas artefak -> status sistem.
CLASS_TO_STATUS: dict[int, CurationStatus] = {
    0: CurationStatus.INVALID,
    50: CurationStatus.UNCERTAIN,
    100: CurationStatus.VALID,
}
EXTERNAL_RULE_VERSION = "external-rule-v1"
GUARDRAIL_RULE_VERSION = "curation-guardrail-v1"
UNKNOWN_TOKEN = "unknown"

DEFAULT_MAX_RADIUS_KM = 36.0
SUPPORTED_KEYWORDS = frozenset({"handuk", "sarung", "kardus"})

# Disalin dari BLACKLIST_PATTERN data engineering (classify_vendors).
BLACKLIST_PATTERN = re.compile(
    r"\b("
    r"bekas|rosok|rongsok|second|loak|daur ulang|"
    r"tangan|tinju|jok|motor|mobil|helm|bantal|guling|pisau|hp|ponsel|kacamata|optik|"
    r"barber|cukur|salon|spa|laundry|binatu|"
    r"swalayan|toserba|serba ada|borma|supermarket|minimarket|"
    r"perabotan|bengkel|ekspedisi|kargo|losmen|pondok|roti"
    r")\b"
)

# Stopwords nama kota/lokasi agar tidak bias saat inferensi lintas kota.
_KOTA_STOPWORDS = re.compile(
    r"\b(semarang|malang|solo|surakarta|bandung|surabaya|matos|klewer|grogol|supomo|langsep)\b"
)


def _fix_mojibake(text: str) -> str:
    try:
        fixed = text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        fixed = text
    return fixed.replace("–", "-").replace("—", "-").replace("\u202f", " ").strip()


def normalize_text_for_ml(text: Optional[Any]) -> str:
    """Normalisasi teks vendor persis seperti pipeline data engineering."""
    if text is None:
        return ""
    value = _fix_mojibake(str(text)).lower()
    value = re.sub(r"\bhandoek\b", "handuk", value)
    value = re.sub(r"\btowel\b", "handuk towel", value)
    value = re.sub(r"\b(doos|dus|cardbox|karton)\b", "kardus", value)
    value = re.sub(r"\bseperai\b", "seprai", value)
    value = _KOTA_STOPWORDS.sub(" ", value)
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def build_ml_curation_text(
    keyword: str,
    tipe_toko: Optional[str],
    nama_toko: Optional[str],
) -> str:
    """Template inferensi ``classify_vendors`` untuk satu keyword."""
    keyword_value = str(keyword or "").strip().lower()
    nama_ml = normalize_text_for_ml(nama_toko)
    tipe_raw = str(tipe_toko or "").strip()
    tipe_ml = "unknown" if not tipe_raw or tipe_raw.lower() == "unknown" else normalize_text_for_ml(tipe_raw)
    return f"produk {keyword_value} tipe {tipe_ml} nama {nama_ml}"


def build_curation_text(features: CurationFeatureInput) -> str:
    """Template teks training Model 1 (dipertahankan untuk kompatibilitas).

    Template: ``Produk training: <keyword> Tipe toko: <tipe_toko> Nama toko: <nama_toko>``.
    Inferensi produksi memakai :func:`build_ml_curation_text` agar sama dengan
    fungsi data engineering ``classify_vendors``.
    """
    keyword = (features.keyword or UNKNOWN_TOKEN).strip()
    tipe_toko = (features.tipe_toko or UNKNOWN_TOKEN).strip()
    nama_toko = (features.nama_toko or UNKNOWN_TOKEN).strip()
    return (
        f"Produk training: {keyword} "
        f"Tipe toko: {tipe_toko} "
        f"Nama toko: {nama_toko}"
    )


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _supported_keywords(keyword: Optional[str], category: str) -> list[str]:
    raw = keyword if keyword and str(keyword).strip() else category
    result: list[str] = []
    for part in str(raw or "").split(","):
        candidate = part.strip().lower()
        if candidate in SUPPORTED_KEYWORDS and candidate not in result:
            result.append(candidate)
    return result


class CurationService:
    """Menjalankan Model 1 + guardrail deterministik lalu memetakan status."""

    def __init__(self, loader: ModelLoader | None = None) -> None:
        self._loader = loader or model_loader

    @property
    def model_version(self) -> str:
        return self._loader.version

    def _guardrail(
        self,
        *,
        vendor_id: str,
        category: str,
        reason: str,
    ) -> CurationResult:
        return CurationResult(
            vendor_id=vendor_id,
            category=category,
            status=CurationStatus.INVALID,
            confidence=1.0,
            keakuratan=0.0,
            alasan_evaluasi=reason,
            matched_keyword=None,
            model_version=self.model_version,
            evaluated_at=datetime.now(timezone.utc),
        )

    def evaluate(
        self,
        *,
        vendor_id: str,
        category: str,
        features: CurationFeatureInput | Mapping[str, Any],
        max_radius_km: float = DEFAULT_MAX_RADIUS_KM,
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

        # Layer 1: guardrail deterministik (urutan sama dengan classify_vendors).
        nama = (parsed.nama_toko or "").strip()
        if not nama:
            return self._guardrail(
                vendor_id=vendor_id,
                category=category,
                reason="Gagal: Nama toko kosong",
            )

        status_raw = " ".join(
            part for part in (parsed.status_raw, parsed.business_status) if part
        ).lower()
        status_normalized = status_raw.replace("_", " ")
        if (
            "tutup permanen" in status_raw
            or "permanently closed" in status_normalized
            or "closed permanently" in status_normalized
        ):
            return self._guardrail(
                vendor_id=vendor_id,
                category=category,
                reason="Gagal: Toko tutup permanen",
            )

        jarak = _as_float(parsed.jarak)
        if jarak is not None and jarak > float(max_radius_km):
            return self._guardrail(
                vendor_id=vendor_id,
                category=category,
                reason=f"Gagal: Di luar radius {max_radius_km} km ({jarak} km)",
            )

        tipe = (parsed.tipe_toko or "").strip()
        blacklist_match = BLACKLIST_PATTERN.search(f"{nama} {tipe}".lower())
        if blacklist_match:
            return self._guardrail(
                vendor_id=vendor_id,
                category=category,
                reason=f"Gagal Blacklist (kata: '{blacklist_match.group(0)}')",
            )

        keywords = _supported_keywords(parsed.keyword, category)
        if not keywords:
            raw_keyword = parsed.keyword if parsed.keyword and str(parsed.keyword).strip() else category
            return self._guardrail(
                vendor_id=vendor_id,
                category=category,
                reason=f"Gagal: Keyword tidak didukung ({raw_keyword})",
            )

        # Layer 2: prediksi Model 1 per keyword valid, ambil skor tertinggi.
        model = self._loader.curation  # raises ModelNotLoadedError bila gagal
        best_score = 0.0
        best_keyword = keywords[0]
        best_class = 0
        for keyword in keywords:
            text = build_ml_curation_text(keyword, tipe, nama)
            predicted_class = int(model.predict([text])[0])
            predicted_score = predicted_class / 100.0
            if predicted_score >= best_score:
                best_score = predicted_score
                best_keyword = keyword
                best_class = predicted_class

        best_text = build_ml_curation_text(best_keyword, tipe, nama)
        probabilities = model.predict_proba([best_text])[0]
        classes = [int(item) for item in model.classes_]
        class_index = classes.index(best_class)
        confidence = round(float(probabilities[class_index]), 6)

        if best_score == 1.0:
            reason = f"Lulus Utama (Skor 1.0 - Keyword: {best_keyword})"
        elif best_score == 0.5:
            reason = f"Lulus Potensial (Skor 0.5 - Keyword: {best_keyword})"
        else:
            reason = f"Gagal Model ML (Skor 0.0 - Keyword: {best_keyword})"

        return CurationResult(
            vendor_id=vendor_id,
            category=category,
            status=CLASS_TO_STATUS[best_class],
            confidence=confidence,
            keakuratan=best_score,
            alasan_evaluasi=reason,
            matched_keyword=best_keyword,
            model_version=self.model_version,
            evaluated_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def _external_rule(
        features: CurationFeatureInput, category: str
    ) -> tuple[CurationStatus, float]:
        """Aturan pre-kurasi lama; dipertahankan untuk kompatibilitas API internal."""
        operational = (features.business_status or "").upper() == "OPERATIONAL"
        haystack = " ".join(
            [features.nama_toko or "", *(features.types or [])]
        ).lower()
        category_match = bool(category) and category.lower() in haystack
        if operational and category_match:
            return CurationStatus.VALID, 0.5
        return CurationStatus.UNCERTAIN, 0.5


def curation_feature_from_vendor(
    vendor: Mapping[str, Any],
    category: str,
    user_location: Optional[Mapping[str, Any]] = None,
) -> CurationFeatureInput:
    """Ambil fitur Model 1 dari dokumen ``VendorSchema``/MongoDB.

    Jarak efektif diambil dari ``distance_km`` (hasil retrieval) lalu ``jarak``
    dokumen; bila tidak ada, dihitung Haversine terhadap ``user_location``.
    """
    source = vendor.get("source", "internal_db")
    keyword = vendor.get("keyword")
    if not keyword and source != "google_places":
        keyword = category

    jarak = _as_float(vendor.get("distance_km"))
    if jarak is None:
        jarak = _as_float(vendor.get("jarak"))
    if jarak is None and user_location:
        location = vendor.get("location") or {}
        lat = location.get("latitude", vendor.get("latitude"))
        lon = location.get("longitude", vendor.get("longitude"))
        user_lat = user_location.get("latitude")
        user_lon = user_location.get("longitude")
        if None not in (lat, lon, user_lat, user_lon):
            try:
                jarak = round(
                    float(
                        haversine_km(
                            float(user_lat), float(user_lon), float(lat), float(lon)
                        )
                    ),
                    3,
                )
            except (TypeError, ValueError):
                jarak = None

    status_raw = vendor.get("status") or vendor.get("_status_raw") or None
    return CurationFeatureInput(
        keyword=keyword or None,
        tipe_toko=vendor.get("tipe_toko") or None,
        nama_toko=vendor.get("nama_toko") or None,
        source=source,
        business_status=vendor.get("business_status"),
        types=list(vendor.get("types") or []),
        jarak=jarak,
        status_raw=str(status_raw) if status_raw else None,
    )
