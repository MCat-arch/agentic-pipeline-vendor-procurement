import pytest

from app.models.model_loader import ModelLoader, ModelNotLoadedError
from app.schemas import CurationFeatureInput, CurationStatus
from app.services.curation_service import (
    CLASS_TO_STATUS,
    DEFAULT_MAX_RADIUS_KM,
    CurationService,
    build_curation_text,
    build_ml_curation_text,
    curation_feature_from_vendor,
    normalize_text_for_ml,
)


@pytest.fixture(scope="module")
def loaded_loader():
    loader = ModelLoader()
    loader.load()
    assert loader.curation_ready
    return loader


@pytest.fixture
def service(loaded_loader):
    return CurationService(loaded_loader)


class _FakeLoader:
    version = "1.0.0"

    def __init__(self, model):
        self._curation = model

    @property
    def curation(self):
        return self._curation


class _KeywordScoreModel:
    classes_ = [0, 50, 100]

    def __init__(self, scores_by_keyword):
        self.scores = scores_by_keyword

    def _classes(self, texts):
        result = []
        for text in texts:
            predicted = 0
            for keyword, score in self.scores.items():
                if f"produk {keyword} " in text:
                    predicted = score
                    break
            result.append(predicted)
        return result

    def predict(self, texts):
        return self._classes(texts)

    def predict_proba(self, texts):
        rows = []
        for predicted in self._classes(texts):
            row = [0.05, 0.05, 0.05]
            row[self.classes_.index(predicted)] = 0.9
            rows.append(row)
        return rows


def test_class_to_status_mapping_matches_contract():
    assert CLASS_TO_STATUS == {
        0: CurationStatus.INVALID,
        50: CurationStatus.UNCERTAIN,
        100: CurationStatus.VALID,
    }


def test_build_curation_text_template():
    text = build_curation_text(
        CurationFeatureInput(
            keyword="sarung", tipe_toko="Toko Pakaian", nama_toko="Aisyah Sarung Premium"
        )
    )
    assert text == "Produk training: sarung Tipe toko: Toko Pakaian Nama toko: Aisyah Sarung Premium"


def test_build_curation_text_uses_unknown_for_missing_fields():
    text = build_curation_text(CurationFeatureInput(nama_toko="Toko Aja"))
    assert text == "Produk training: unknown Tipe toko: unknown Nama toko: Toko Aja"


def test_ml_curation_text_matches_data_engineering_normalization():
    assert normalize_text_for_ml("Handuk Handoek Surabaya, Doos!") == "handuk handuk kardus"
    assert (
        build_ml_curation_text("sarung", "Toko Pakaian", "Aisyah Sarung Premium")
        == "produk sarung tipe toko pakaian nama aisyah sarung premium"
    )
    assert build_ml_curation_text("kardus", "unknown", "Toko A") == (
        "produk kardus tipe unknown nama toko a"
    )


@pytest.mark.parametrize(
    "keyword,tipe,nama,expected",
    [
        ("sarung", "Toko Pakaian", "Aisyah Sarung Premium", CurationStatus.VALID),
        ("kardus bekas", "Toko", "Toko Pelangi", CurationStatus.INVALID),
        ("makanan", "Toko", "Toko Seprai", CurationStatus.INVALID),
    ],
)
def test_evaluate_known_cases(service, keyword, tipe, nama, expected):
    result = service.evaluate(
        vendor_id="vendor_001",
        category=keyword,
        features={"keyword": keyword, "tipe_toko": tipe, "nama_toko": nama},
    )

    assert result.vendor_id == "vendor_001"
    assert result.category == keyword
    assert result.status is expected
    assert 0.0 <= result.confidence <= 1.0
    assert result.model_version == "1.0.0"
    assert result.evaluated_at.tzinfo is not None


def test_model_result_exposes_keakuratan_and_reason(service):
    result = service.evaluate(
        vendor_id="v-valid",
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko Pakaian",
            "nama_toko": "Aisyah Sarung Premium",
        },
    )
    assert result.status is CurationStatus.VALID
    assert result.keakuratan == 1.0
    assert result.matched_keyword == "sarung"
    assert result.alasan_evaluasi == "Lulus Utama (Skor 1.0 - Keyword: sarung)"


def test_curation_status_is_tied_to_vendor_and_category(service):
    """Vendor yang sama bisa VALID untuk satu kategori dan INVALID untuk kategori lain."""
    vendor_id = "vendor_sama"
    valid = service.evaluate(
        vendor_id=vendor_id,
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko",
            "nama_toko": "Aisyah Sarung Premium",
        },
    )
    invalid = service.evaluate(
        vendor_id=vendor_id,
        category="kardus bekas",
        features={
            "keyword": "kardus bekas",
            "tipe_toko": "Toko",
            "nama_toko": "Aisyah Sarung Premium",
        },
    )

    assert valid.status is CurationStatus.VALID
    assert invalid.status is CurationStatus.INVALID
    assert valid.category != invalid.category


def test_result_serializes_status_as_string(service):
    result = service.evaluate(
        vendor_id="v1",
        category="sarung",
        features={"keyword": "sarung", "tipe_toko": "Toko Pakaian", "nama_toko": "Toko Sarung"},
    )
    payload = result.model_dump(mode="json")
    assert payload["status"] in {"VALID", "UNCERTAIN", "INVALID"}
    assert set(payload) == {
        "vendor_id",
        "category",
        "status",
        "confidence",
        "keakuratan",
        "alasan_evaluasi",
        "matched_keyword",
        "model_version",
        "evaluated_at",
    }


def test_guardrail_empty_name_is_invalid(service):
    result = service.evaluate(
        vendor_id="v-empty",
        category="sarung",
        features={"keyword": "sarung", "tipe_toko": "Toko", "nama_toko": "   "},
    )
    assert result.status is CurationStatus.INVALID
    assert result.keakuratan == 0.0
    assert result.alasan_evaluasi == "Gagal: Nama toko kosong"


def test_guardrail_permanently_closed_is_invalid(service):
    result = service.evaluate(
        vendor_id="v-closed",
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko",
            "nama_toko": "Aisyah Sarung Premium",
            "business_status": "CLOSED_PERMANENTLY",
        },
    )
    assert result.status is CurationStatus.INVALID
    assert result.alasan_evaluasi == "Gagal: Toko tutup permanen"


def test_guardrail_radius_uses_default_36_km(service):
    assert DEFAULT_MAX_RADIUS_KM == 36.0
    too_far = service.evaluate(
        vendor_id="v-far",
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko Pakaian",
            "nama_toko": "Aisyah Sarung Premium",
            "jarak": 40.0,
        },
    )
    assert too_far.status is CurationStatus.INVALID
    assert "Di luar radius 36.0 km" in (too_far.alasan_evaluasi or "")

    inside = service.evaluate(
        vendor_id="v-inside",
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko Pakaian",
            "nama_toko": "Aisyah Sarung Premium",
            "jarak": 35.0,
        },
    )
    assert inside.status is CurationStatus.VALID


def test_guardrail_blacklist_and_unsupported_keyword(service):
    blacklisted = service.evaluate(
        vendor_id="v-blacklist",
        category="handuk",
        features={
            "keyword": "handuk",
            "tipe_toko": "Toko",
            "nama_toko": "Toko Handuk Bekas",
        },
    )
    assert blacklisted.status is CurationStatus.INVALID
    assert "Blacklist" in (blacklisted.alasan_evaluasi or "")
    assert "bekas" in (blacklisted.alasan_evaluasi or "")

    unsupported = service.evaluate(
        vendor_id="v-unsupported",
        category="makanan",
        features={
            "keyword": "makanan",
            "tipe_toko": "Toko",
            "nama_toko": "Toko Pelangi",
        },
    )
    assert unsupported.status is CurationStatus.INVALID
    assert unsupported.alasan_evaluasi == "Gagal: Keyword tidak didukung (makanan)"


def test_multiple_keywords_use_highest_predicted_score():
    model = _KeywordScoreModel({"handuk": 50, "sarung": 100})
    service = CurationService(_FakeLoader(model))
    result = service.evaluate(
        vendor_id="v-multi",
        category="handuk",
        features={
            "keyword": "handuk, sarung",
            "tipe_toko": "Toko Pakaian",
            "nama_toko": "Toko Aisyah",
        },
    )
    assert result.status is CurationStatus.VALID
    assert result.keakuratan == 1.0
    assert result.matched_keyword == "sarung"
    assert result.confidence == pytest.approx(0.9)
    assert result.alasan_evaluasi == "Lulus Utama (Skor 1.0 - Keyword: sarung)"


def test_external_candidate_with_core_text_uses_model(service):
    result = service.evaluate(
        vendor_id="places_1",
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko Pakaian",
            "nama_toko": "Aisyah Sarung Premium",
            "source": "google_places",
            "business_status": "OPERATIONAL",
        },
    )
    assert result.model_version == "1.0.0"
    assert result.status is CurationStatus.VALID


def test_external_candidate_is_still_subject_to_guardrails(service):
    empty_name = service.evaluate(
        vendor_id="places_2",
        category="clothing_store",
        features={
            "source": "google_places",
            "business_status": "OPERATIONAL",
            "types": ["clothing_store", "store"],
        },
    )
    assert empty_name.status is CurationStatus.INVALID
    assert empty_name.alasan_evaluasi == "Gagal: Nama toko kosong"

    closed = service.evaluate(
        vendor_id="places_3",
        category="sarung",
        features={
            "keyword": "sarung",
            "tipe_toko": "Toko Pakaian",
            "nama_toko": "Aisyah Sarung Premium",
            "source": "google_places",
            "business_status": "CLOSED_PERMANENTLY",
        },
    )
    assert closed.status is CurationStatus.INVALID
    assert closed.alasan_evaluasi == "Gagal: Toko tutup permanen"


def test_internal_candidate_without_name_is_rejected_by_guardrail(loaded_loader):
    service = CurationService(loaded_loader)
    result = service.evaluate(
        vendor_id="internal_1",
        category="sarung",
        features={"source": "internal_db"},
    )
    assert result.status is CurationStatus.INVALID
    assert result.model_version == "1.0.0"
    assert result.alasan_evaluasi == "Gagal: Nama toko kosong"


def test_missing_model_raises_not_loaded(tmp_path):
    loader = ModelLoader(
        curation_path=str(tmp_path / "missing.joblib"),
        ranking_path=str(tmp_path / "missing.joblib"),
    )
    loader.load()
    service = CurationService(loader)
    with pytest.raises(ModelNotLoadedError):
        service.evaluate(
            vendor_id="v1",
            category="sarung",
            features={"keyword": "sarung", "tipe_toko": "Toko", "nama_toko": "Toko"},
        )


def test_evaluate_requires_vendor_id_and_category(service):
    with pytest.raises(ValueError):
        service.evaluate(vendor_id="", category="sarung", features={})
    with pytest.raises(ValueError):
        service.evaluate(vendor_id="v1", category="", features={})


def test_curation_feature_from_vendor_document():
    features = curation_feature_from_vendor(
        {
            "keyword": "kardus",
            "tipe_toko": "Pabrik",
            "nama_toko": "CV Satria Box",
            "source": "internal_db",
        },
        category="kardus",
    )
    assert features.keyword == "kardus"
    assert features.tipe_toko == "Pabrik"
    assert features.nama_toko == "CV Satria Box"
    assert features.source == "internal_db"

    no_keyword = curation_feature_from_vendor({"nama_toko": "Toko A"}, category="sarung")
    assert no_keyword.keyword == "sarung"


def test_curation_feature_resolves_effective_distance_and_status():
    from_location = curation_feature_from_vendor(
        {
            "nama_toko": "Toko A",
            "tipe_toko": "Toko",
            "keyword": "sarung",
            "location": {"latitude": -7.2750, "longitude": 112.7800},
            "status": "Tutup Permanen",
        },
        category="sarung",
        user_location={"latitude": -7.2575, "longitude": 112.7521},
    )
    assert from_location.jarak == pytest.approx(3.641, abs=0.01)
    assert from_location.status_raw == "Tutup Permanen"

    prefers_retrieval_distance = curation_feature_from_vendor(
        {"nama_toko": "Toko A", "keyword": "sarung", "distance_km": 4.2, "jarak": 99.0},
        category="sarung",
    )
    assert prefers_retrieval_distance.jarak == 4.2
