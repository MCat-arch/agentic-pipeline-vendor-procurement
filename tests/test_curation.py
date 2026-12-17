import pytest

from app.models.model_loader import ModelLoader, ModelNotLoadedError
from app.schemas import CurationFeatureInput, CurationStatus
from app.services.curation_service import (
    CLASS_TO_STATUS,
    EXTERNAL_RULE_VERSION,
    CurationService,
    build_curation_text,
    curation_feature_from_vendor,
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


@pytest.mark.parametrize(
    "keyword,tipe,nama,expected",
    [
        ("sarung", "Toko Pakaian", "Aisyah Sarung Premium", CurationStatus.VALID),
        ("kardus bekas", "Toko", "Toko Pelangi", CurationStatus.INVALID),
        ("makanan", "Toko", "Toko Seprai", CurationStatus.UNCERTAIN),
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
        "model_version",
        "evaluated_at",
    }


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


def test_external_candidate_without_core_text_uses_fallback_rule(service):
    match = service.evaluate(
        vendor_id="places_2",
        category="clothing_store",
        features={
            "source": "google_places",
            "business_status": "OPERATIONAL",
            "types": ["clothing_store", "store"],
        },
    )
    assert match.model_version == EXTERNAL_RULE_VERSION == "external-rule-v1"
    assert match.status is CurationStatus.VALID
    assert match.confidence == 0.5

    closed = service.evaluate(
        vendor_id="places_3",
        category="clothing_store",
        features={
            "source": "google_places",
            "business_status": "CLOSED_PERMANENTLY",
            "types": ["clothing_store"],
        },
    )
    assert closed.model_version == EXTERNAL_RULE_VERSION
    assert closed.status is CurationStatus.UNCERTAIN

    mismatch = service.evaluate(
        vendor_id="places_4",
        category="hardware_store",
        features={
            "source": "google_places",
            "business_status": "OPERATIONAL",
            "types": ["clothing_store"],
        },
    )
    assert mismatch.status is CurationStatus.UNCERTAIN


def test_internal_candidate_without_text_does_not_use_external_rule(loaded_loader):
    service = CurationService(loaded_loader)
    result = service.evaluate(
        vendor_id="internal_1",
        category="sarung",
        features={"source": "internal_db"},
    )
    # Tetap lewat Model 1 (nilai unknown), bukan external-rule-v1.
    assert result.model_version == "1.0.0"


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


def test_missing_model_still_serves_external_fallback_rule(tmp_path):
    loader = ModelLoader(
        curation_path=str(tmp_path / "missing.joblib"),
        ranking_path=str(tmp_path / "missing.joblib"),
    )
    loader.load()
    service = CurationService(loader)
    result = service.evaluate(
        vendor_id="places_5",
        category="clothing_store",
        features={
            "source": "google_places",
            "business_status": "OPERATIONAL",
            "types": ["clothing_store"],
        },
    )
    assert result.model_version == "external-rule-v1"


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
