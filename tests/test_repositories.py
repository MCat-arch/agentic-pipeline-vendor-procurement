import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.database.repositories import (
    CurationRepository,
    EnrichmentRepository,
    ModelRegistryRepository,
    ProductRepository,
    RecommendationLogRepository,
    ShippingRepository,
    VendorRepository,
    build_geo_near_pipeline,
    build_vector_search_pipeline,
    vendor_doc_to_schema,
)

UTC = timezone.utc


def _vendor_doc(vendor_id="VND-001", place_id="ChIJ001", keyword="sarung", **extra):
    lat, lon = -7.2346838, 112.7576228
    doc = {
        "id": vendor_id,
        "keyword": keyword,
        "nama_toko": "Aisyah Sarung Premium",
        "tipe_toko": "Toko Pakaian",
        "keakuratan": 1.0,
        "jarak": 1.99,
        "review": 5.0,
        "review_count": 23,
        "review_user": [{"nama": "Nanda", "rating": 5, "isi_review": "bagus"}],
        "jam_buka": "Senin: 08.00-17.00",
        "website": None,
        "telephone": "0812-2246-0886",
        "link_gmaps": "https://maps.google.com/?q=-7.23,112.75",
        "place_id": place_id,
        "source": "internal_db",
        "location": {
            "latitude": lat,
            "longitude": lon,
            "geo": {"type": "Point", "coordinates": [lon, lat]},
        },
        "embedding": [0.1] * 384,
        "embedding_text": "Kategori: sarung",
    }
    doc.update(extra)
    return doc


# ---------------------------------------------------------------------------
# Pure pipeline builders
# ---------------------------------------------------------------------------
def test_geo_near_pipeline_uses_lon_lat_and_meters():
    pipeline = build_geo_near_pipeline(-7.25, 112.75, 25.0, keyword="sarung", limit=10)
    geo = pipeline[0]["$geoNear"]
    assert geo["near"] == {"type": "Point", "coordinates": [112.75, -7.25]}
    assert geo["maxDistance"] == 25000.0
    assert geo["key"] == "location.geo"
    assert geo["spherical"] is True
    assert geo["distanceField"] == "distance_m"
    assert pipeline[1] == {"$match": {"keyword": "sarung"}}
    assert any("$limit" in stage and stage["$limit"] == 10 for stage in pipeline)


def test_geo_near_without_keyword_has_no_match_stage():
    pipeline = build_geo_near_pipeline(-7.25, 112.75, 10.0)
    assert all("$match" not in stage for stage in pipeline)


def test_geo_near_rejects_invalid_args():
    with pytest.raises(ValueError):
        build_geo_near_pipeline(-7.25, 112.75, 0)
    with pytest.raises(ValueError):
        build_geo_near_pipeline(-7.25, 112.75, 10, limit=0)


def test_vector_search_pipeline_contract():
    pipeline = build_vector_search_pipeline(
        [0.1, 0.2], keyword="sarung", limit=5
    )
    search = pipeline[0]["$vectorSearch"]
    assert search["index"] == "vendor_vector_index"
    assert search["path"] == "embedding"
    assert search["queryVector"] == [0.1, 0.2]
    assert search["limit"] == 5
    assert search["numCandidates"] >= 5
    assert search["filter"] == {"keyword": "sarung", "source": "internal_db"}
    score_stage = pipeline[1]
    assert score_stage["$addFields"]["vector_score"] == {"$meta": "vectorSearchScore"}
    assert pipeline[2]["$project"]["_id"] == 0
    assert pipeline[2]["$project"]["embedding"] == 0


def test_vector_search_pipeline_without_filter():
    pipeline = build_vector_search_pipeline([0.1], keyword=None, source=None, limit=3)
    assert "filter" not in pipeline[0]["$vectorSearch"]


# ---------------------------------------------------------------------------
# VendorRepository
# ---------------------------------------------------------------------------
def test_vendor_upsert_get_and_count(mock_db):
    repo = VendorRepository(mock_db)

    async def scenario():
        await repo.upsert_vendor(_vendor_doc())
        found = await repo.get_by_id("VND-001")
        assert found["nama_toko"] == "Aisyah Sarung Premium"
        assert await repo.get_by_place_id("ChIJ001") is not None
        assert await repo.count_by_keyword("sarung") == 1
        assert await repo.count_by_keyword("kardus") == 0

        # Upsert ulang memperbarui dokumen, bukan menduplikasi.
        await repo.upsert_vendor(_vendor_doc(place_id="ChIJ001", nama_toko="Nama Baru"))
        assert await repo.count_by_keyword("sarung") == 1
        assert (await repo.get_by_id("VND-001"))["nama_toko"] == "Nama Baru"
        assert await repo.get_by_place_id("ChIJ001") is not None

    asyncio.run(scenario())


def test_vendor_upsert_requires_id(mock_db):
    repo = VendorRepository(mock_db)
    with pytest.raises(ValueError):
        asyncio.run(repo.upsert_vendor({"nama_toko": "Tanpa ID"}))


def test_vendor_doc_to_schema_strips_heavy_fields():
    schema = vendor_doc_to_schema(_vendor_doc(vector_score=0.91))
    assert schema.id == "VND-001"
    assert schema.location.geo.coordinates == [112.7576228, -7.2346838]
    assert schema.vector_score == 0.91
    assert "embedding" not in schema.model_dump()


def test_vendor_list_by_keyword_filters_source(mock_db):
    repo = VendorRepository(mock_db)

    async def scenario():
        await repo.upsert_vendor(_vendor_doc("VND-001"))
        await repo.upsert_vendor(_vendor_doc("VND-002", place_id="ChIJ002"))
        await repo.upsert_vendor(
            _vendor_doc("VND-003", place_id="EXT-1", keyword="kardus", source="google_places")
        )
        rows = await repo.list_by_keyword("sarung")
        assert {r["id"] for r in rows} == {"VND-001", "VND-002"}
        assert "embedding" not in rows[0]

    asyncio.run(scenario())


class _FakeAggregateCursor:
    def __init__(self, rows):
        self._rows = rows
        self.length = None

    async def to_list(self, length=None):
        self.length = length
        return list(self._rows)


class _FakeAggregateCollection:
    def __init__(self, rows):
        self.rows = rows
        self.pipelines = []

    def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        return _FakeAggregateCursor(self.rows)


class _FakeDb:
    def __init__(self, rows):
        self.collection = _FakeAggregateCollection(rows)

    def __getitem__(self, name):
        assert name == "vendors"
        return self.collection


def test_vendor_find_nearby_runs_geo_pipeline():
    fake_db = _FakeDb([{"id": "VND-001", "distance_km": 1.2}])
    repo = VendorRepository(fake_db)
    rows = asyncio.run(repo.find_nearby(-7.25, 112.75, 25.0, keyword="sarung", limit=5))
    assert rows[0]["distance_km"] == 1.2
    pipeline = fake_db.collection.pipelines[0]
    assert "$geoNear" in pipeline[0]
    assert "limit" not in pipeline[0]["$geoNear"]
    assert pipeline[1] == {"$match": {"keyword": "sarung"}}


def test_vendor_vector_search_runs_vector_pipeline():
    fake_db = _FakeDb([{"id": "VND-001", "vector_score": 0.88}])
    repo = VendorRepository(fake_db)
    rows = asyncio.run(repo.vector_search([0.5, 0.5], keyword="sarung", limit=4))
    assert rows == [{"id": "VND-001", "vector_score": 0.88}]
    pipeline = fake_db.collection.pipelines[0]
    assert pipeline[0]["$vectorSearch"]["index"] == "vendor_vector_index"
    assert pipeline[0]["$vectorSearch"]["limit"] == 4


class _AsyncAggregateCollection(_FakeAggregateCollection):
    """Meniru PyMongo >= 4.20: aggregate adalah coroutine yang menghasilkan cursor."""

    async def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        return _FakeAggregateCursor(self.rows)


class _AsyncAggregateDb:
    def __init__(self, rows):
        self.collection = _AsyncAggregateCollection(rows)

    def __getitem__(self, name):
        assert name == "vendors"
        return self.collection


def test_vendor_aggregate_supports_coroutine_aggregate_pymongo_4_20():
    fake_db = _AsyncAggregateDb([{"id": "VND-001", "vector_score": 0.91}])
    repo = VendorRepository(fake_db)

    rows = asyncio.run(repo.vector_search([0.5, 0.5], keyword="sarung", limit=4))
    assert rows == [{"id": "VND-001", "vector_score": 0.91}]

    geo_rows = asyncio.run(repo.find_nearby(-7.25, 112.75, 25.0, keyword="sarung", limit=5))
    assert geo_rows[0]["id"] == "VND-001"
    assert len(fake_db.collection.pipelines) == 2


# ---------------------------------------------------------------------------
# ProductRepository
# ---------------------------------------------------------------------------
def test_product_upsert_list_find_delete(mock_db):
    repo = ProductRepository(mock_db)

    async def scenario():
        await repo.upsert_product(
            "VND-001", "sarung", {"name": "Sarung Katun", "unit_price": 85000}
        )
        await repo.upsert_product(
            "VND-001", "sarung", {"name": "Sarung Katun", "unit_price": 90000}
        )
        rows = await repo.list_products("VND-001", "sarung")
        assert len(rows) == 1
        assert rows[0]["unit_price"] == 90000
        assert rows[0]["product_key"] == "name:Sarung Katun"
        assert rows[0]["retrieved_at"] is not None

        found = await repo.find_product("VND-001", "sarung", name="Sarung Katun")
        assert found["unit_price"] == 90000

        await repo.upsert_product(
            "VND-001", "sarung", {"product_id": "P-1", "name": "Sarung Katun", "unit_price": 100000}
        )
        assert len(await repo.list_products("VND-001", "sarung")) == 2

        assert await repo.delete_products("VND-001", "sarung") == 2
        assert await repo.list_products("VND-001", "sarung") == []

    asyncio.run(scenario())


def test_product_requires_identity(mock_db):
    repo = ProductRepository(mock_db)
    with pytest.raises(ValueError):
        asyncio.run(repo.upsert_product("VND-001", "sarung", {"unit_price": 1}))


# ---------------------------------------------------------------------------
# CurationRepository
# ---------------------------------------------------------------------------
def test_curation_upsert_and_status_filter(mock_db):
    repo = CurationRepository(mock_db)

    async def scenario():
        await repo.upsert_evaluation(
            vendor_id="VND-001", category="sarung", status="VALID",
            confidence=0.95, model_version="1.0.0",
        )
        await repo.upsert_evaluation(
            vendor_id="VND-001", category="kardus", status="UNCERTAIN", confidence=0.5
        )
        await repo.upsert_evaluation(
            vendor_id="VND-002", category="sarung", status="INVALID", confidence=0.05
        )

        # Update pasangan yang sama menimpa, bukan duplikat.
        await repo.upsert_evaluation(
            vendor_id="VND-001", category="sarung", status="VALID", confidence=0.97
        )
        record = await repo.get_evaluation("VND-001", "sarung")
        assert record["confidence"] == 0.97
        assert record["status"] == "VALID"
        assert record["evaluated_at"] is not None

        # Status terikat pada (vendor, kategori).
        assert (await repo.get_evaluation("VND-001", "kardus"))["status"] == "UNCERTAIN"

        valid = await repo.list_valid("sarung")
        assert [r["vendor_id"] for r in valid] == ["VND-001"]
        assert len(await repo.list_by_status("VALID")) == 1
        assert len(await repo.list_by_status("INVALID")) == 1

    asyncio.run(scenario())


def test_curation_rejects_unknown_status(mock_db):
    repo = CurationRepository(mock_db)
    with pytest.raises(ValueError):
        asyncio.run(
            repo.upsert_evaluation(vendor_id="VND-001", category="sarung", status="MAYBE")
        )


# ---------------------------------------------------------------------------
# EnrichmentRepository
# ---------------------------------------------------------------------------
def test_enrichment_cache_and_expiry(mock_db):
    repo = EnrichmentRepository(mock_db)
    now = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)

    async def scenario():
        await repo.save_result(
            vendor_id="VND-001",
            task_type="business",
            payload={"formatted_address": "Jl. Sudirman"},
            provenance={"source_type": "google_places"},
            expires_at=now + timedelta(days=7),
        )
        fresh = await repo.get_result("VND-001", "business", now=now)
        assert fresh["payload"]["formatted_address"] == "Jl. Sudirman"

        expired = await repo.get_result(
            "VND-001", "business", now=now + timedelta(days=8)
        )
        assert expired is None

        # Task berbeda untuk vendor yang sama tidak saling menimpa.
        await repo.save_result(
            vendor_id="VND-001", task_type="product",
            payload={"match_status": "matched", "unit_price": 85000},
        )
        assert (await repo.get_result("VND-001", "product"))["payload"]["unit_price"] == 85000
        assert await repo.get_result("VND-002", "product") is None

        assert await repo.delete_result("VND-001", "business") is True
        assert await repo.get_result("VND-001", "business", now=now) is None

    asyncio.run(scenario())


def test_enrichment_requires_ids(mock_db):
    repo = EnrichmentRepository(mock_db)
    with pytest.raises(ValueError):
        asyncio.run(repo.save_result(vendor_id="", task_type="business", payload={}))


# ---------------------------------------------------------------------------
# ShippingRepository
# ---------------------------------------------------------------------------
def test_shipping_quote_idempotent_first_wins(mock_db):
    repo = ShippingRepository(mock_db)

    async def scenario():
        quote = {
            "idempotency_key": "sha256:abc",
            "quote_id": "q_001",
            "vendor_id": "VND-001",
            "destination_district_code": "327301",
            "rates": [{"courier_code": "jne", "price": 10000.0}],
        }
        saved = await repo.save_quote(quote)
        assert saved["quote_id"] == "q_001"
        assert saved["saved_at"] is not None

        # Pemanggilan ulang dengan key sama mengembalikan quote pertama.
        again = await repo.save_quote({**quote, "quote_id": "q_002"})
        assert again["quote_id"] == "q_001"
        assert (await repo.get_by_idempotency_key("sha256:abc"))["quote_id"] == "q_001"
        assert (await repo.get_by_quote_id("q_001"))["idempotency_key"] == "sha256:abc"
        assert await repo.get_by_quote_id("q_002") is None
        assert len(await repo.list_recent()) == 1

    asyncio.run(scenario())


def test_shipping_quote_requires_idempotency_key(mock_db):
    repo = ShippingRepository(mock_db)
    with pytest.raises(ValueError):
        asyncio.run(repo.save_quote({"quote_id": "q_001"}))


# ---------------------------------------------------------------------------
# RecommendationLogRepository
# ---------------------------------------------------------------------------
def test_recommendation_log_lifecycle(mock_db):
    repo = RecommendationLogRepository(mock_db)

    async def scenario():
        created = await repo.create_request("req-1", {"product": {"category": "sarung"}})
        assert created["status"] == "processing"
        assert created["completed_at"] is None

        # create_request idempoten untuk request_id yang sama.
        await repo.create_request("req-1", {"product": {"category": "lain"}})
        current = await repo.get_by_request_id("req-1")
        assert current["request"]["product"]["category"] == "sarung"

        await repo.update_result(
            "req-1",
            status="completed",
            response={"request_id": "req-1", "status": "partial_success"},
            execution_trace=[{"node": "validate_request", "ms": 2}],
        )
        done = await repo.get_by_request_id("req-1")
        assert done["status"] == "completed"
        assert done["response"]["status"] == "partial_success"
        assert done["execution_trace"][0]["node"] == "validate_request"
        assert done["completed_at"] is not None

        await repo.create_request("req-2", {})
        await repo.mark_failed("req-2", errors=[{"type": "DB_DOWN"}])
        failed = await repo.get_by_request_id("req-2")
        assert failed["status"] == "failed"
        assert failed["errors"] == [{"type": "DB_DOWN"}]
        assert failed["completed_at"] is not None

        recent = await repo.list_recent(limit=1)
        assert len(recent) == 1

    asyncio.run(scenario())


def test_recommendation_log_rejects_unknown_status(mock_db):
    repo = RecommendationLogRepository(mock_db)
    with pytest.raises(ValueError):
        asyncio.run(repo.update_result("req-1", status="done"))


# ---------------------------------------------------------------------------
# ModelRegistryRepository
# ---------------------------------------------------------------------------
def test_model_registry_active_version_switch(mock_db):
    repo = ModelRegistryRepository(mock_db)

    async def scenario():
        await repo.register(
            model_name="vendor_curation", version="1.0.0",
            artifact_path="models/curation/firaza_vendor_classifier.joblib",
            metadata={"features": ["review", "keakuratan"]},
            is_active=True,
        )
        assert (await repo.get_active("vendor_curation"))["version"] == "1.0.0"

        await repo.register(
            model_name="vendor_curation", version="1.1.0",
            artifact_path="models/curation/firaza_vendor_classifier.joblib",
            is_active=True,
        )
        active = await repo.get_active("vendor_curation")
        assert active["version"] == "1.1.0"
        assert (await repo.get("vendor_curation", "1.0.0"))["is_active"] is False

        await repo.register(
            model_name="vendor_ranking", version="1.0.0",
            artifact_path="models/ranking-cbf/vendor_cbf_artifact.joblib",
            is_active=True,
        )
        all_models = await repo.list_models()
        assert len(all_models) == 3
        assert len(await repo.list_models(model_name="vendor_ranking")) == 1

        # Registrasi ulang idempoten: tidak membuat duplikat.
        await repo.register(
            model_name="vendor_ranking", version="1.0.0",
            artifact_path="models/ranking-cbf/vendor_cbf_artifact.joblib",
            is_active=True,
        )
        assert len(await repo.list_models(model_name="vendor_ranking")) == 1

        await repo.set_active("vendor_curation", "1.0.0")
        assert (await repo.get_active("vendor_curation"))["version"] == "1.0.0"

    asyncio.run(scenario())
