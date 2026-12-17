import asyncio

from app.database.indexes import (
    COLLECTIONS,
    INDEX_SPECS,
    MODEL_REGISTRY,
    RECOMMENDATION_LOGS,
    SHIPPING_QUOTES,
    VENDOR_CURATION,
    VENDOR_ENRICHMENT,
    VENDORS,
    ensure_all_indexes,
)


def _indexes_for(collection_name: str) -> dict[str, dict]:
    return {
        spec["options"]["name"]: spec for spec in INDEX_SPECS[collection_name]
    }


def test_all_seven_collections_have_index_specs():
    assert set(COLLECTIONS) == set(INDEX_SPECS)
    assert len(COLLECTIONS) == 7


def test_unique_constraints_match_contract():
    assert _indexes_for(VENDORS)["idx_vendor_id_unique"]["options"]["unique"] is True
    assert _indexes_for(VENDORS)["idx_place_id_sparse_unique"]["options"]["sparse"] is True
    assert (
        _indexes_for(VENDOR_CURATION)["idx_curation_vendor_category_unique"]["options"]["unique"]
        is True
    )
    assert (
        _indexes_for(SHIPPING_QUOTES)["idx_shipping_idempotency_unique"]["options"]["unique"]
        is True
    )
    assert (
        _indexes_for(RECOMMENDATION_LOGS)["idx_log_request_id_unique"]["options"]["unique"]
        is True
    )
    assert (
        _indexes_for(MODEL_REGISTRY)["idx_model_name_version_unique"]["options"]["unique"]
        is True
    )


def test_geo_and_ttl_index_specs():
    vendors = _indexes_for(VENDORS)
    assert vendors["idx_location_2dsphere"]["keys"] == [("location.geo", "2dsphere")]

    enrichment = _indexes_for(VENDOR_ENRICHMENT)
    ttl = enrichment["idx_enrichment_expires_ttl"]["options"]
    assert ttl["expireAfterSeconds"] == 0
    assert enrichment["idx_enrichment_expires_ttl"]["keys"] == [("expires_at", 1)]


def test_ensure_all_indexes_is_idempotent(mock_db):
    first = asyncio.run(ensure_all_indexes(mock_db))
    second = asyncio.run(ensure_all_indexes(mock_db))

    assert set(first) == set(COLLECTIONS)
    assert first == second
    for collection_name, names in first.items():
        info = asyncio.run(mock_db[collection_name].index_information())
        for name in names:
            assert name in info

    curation_info = asyncio.run(mock_db[VENDOR_CURATION].index_information())
    assert curation_info["idx_curation_vendor_category_unique"]["unique"] is True
    geo_info = asyncio.run(mock_db[VENDORS].index_information())
    assert geo_info["idx_location_2dsphere"]["key"] == [("location.geo", "2dsphere")]
