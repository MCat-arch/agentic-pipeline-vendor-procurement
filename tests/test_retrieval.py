import pytest

from app.services.retrieval_service import (
    RetrievalService,
    build_retrieval_query_text,
    normalize_candidates,
)


def _vendor_doc(vendor_id="V1", *, lat=-7.26, lon=112.75, **extra):
    return {
        "id": vendor_id,
        "keyword": "sarung",
        "nama_toko": "Toko Sarung",
        "tipe_toko": "Toko",
        "keakuratan": 1.0,
        "jarak": None,
        "review": 4.5,
        "review_count": 20,
        "review_user": None,
        "jam_buka": None,
        "website": None,
        "telephone": None,
        "link_gmaps": None,
        "place_id": f"place-{vendor_id}",
        "source": "internal_db",
        "location": {"latitude": lat, "longitude": lon},
        **extra,
    }


def _request(**overrides):
    base = {
        "product": {
            "category": "sarung",
            "keyword": "sarung",
            "specifications": {"bahan": "katun"},
            "quantity": 2,
            "unit": "pcs",
        },
        "user_location": {"latitude": -7.2575, "longitude": 112.7521},
        "max_distance_km": 25.0,
        "top_k": 3,
        "weights": {"distance": 0.4, "rating": 0.3, "review_count": 0.3},
        "shipping": {"enabled": True},
        "language": "id",
    }
    base.update(overrides)
    return base


class FakeEmbedder:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    async def embed_query(self, text):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("embedding down")
        return [0.1, 0.2, 0.3]


class FakeVendorRepository:
    def __init__(self, vector_docs=None, geo_docs=None, vector_error=None):
        self.vector_docs = vector_docs or []
        self.geo_docs = geo_docs or []
        self.vector_error = vector_error
        self.vector_calls = []
        self.geo_calls = []

    async def vector_search(self, vector, **kwargs):
        self.vector_calls.append(kwargs)
        if self.vector_error:
            raise self.vector_error
        return list(self.vector_docs)

    async def find_nearby(self, latitude, longitude, max_distance_km, **kwargs):
        self.geo_calls.append(
            {"latitude": latitude, "longitude": longitude, "max_distance_km": max_distance_km, **kwargs}
        )
        return list(self.geo_docs)


def test_build_retrieval_query_text_includes_specs():
    text = build_retrieval_query_text(_request())
    assert text == "sarung sarung bahan katun"


@pytest.mark.asyncio
async def test_retrieve_internal_vector_search_filters_radius_and_sets_distance():
    near = _vendor_doc("NEAR", lat=-7.26, lon=112.75)
    far = _vendor_doc("FAR", lat=-7.8, lon=112.75)  # ~60 km
    repo = FakeVendorRepository(vector_docs=[near, far])
    service = RetrievalService(repo, FakeEmbedder())
    request = _request(max_distance_km=25.0)
    raw, metadata = await service.retrieve_internal(request)

    assert metadata["retrieval_mode"] == "vector_search"
    assert metadata["raw_count"] == 2
    assert metadata["within_radius_count"] == 1
    assert [doc["id"] for doc in raw] == ["NEAR"]
    assert raw[0]["distance_km"] == pytest.approx(0.38, abs=0.05)
    assert repo.vector_calls[0]["keyword"] == "sarung"
    assert repo.vector_calls[0]["source"] == "internal_db"
    assert repo.geo_calls == []


@pytest.mark.asyncio
async def test_vector_search_failure_falls_back_to_geo_near():
    repo = FakeVendorRepository(
        vector_error=RuntimeError("index belum ada"),
        geo_docs=[_vendor_doc("GEO", lat=-7.26, lon=112.75, distance_km=1.2)],
    )
    service = RetrievalService(repo, FakeEmbedder())
    raw, metadata = await service.retrieve_internal(_request())

    assert metadata["retrieval_mode"] == "geo_near_fallback"
    assert "index belum ada" in metadata["vector_search_error"]
    assert raw[0]["id"] == "GEO"
    assert raw[0]["distance_km"] == 1.2
    assert len(repo.geo_calls) == 1


@pytest.mark.asyncio
async def test_embedding_failure_falls_back_to_geo_near():
    repo = FakeVendorRepository(
        geo_docs=[_vendor_doc("GEO", lat=-7.26, lon=112.75, distance_km=1.0)]
    )
    embedder = FakeEmbedder(fail=True)
    service = RetrievalService(repo, embedder)
    raw, metadata = await service.retrieve_internal(_request())

    assert metadata["retrieval_mode"] == "geo_near_fallback"
    assert "embedding down" in metadata["embedding_error"]
    assert repo.vector_calls == []
    assert len(raw) == 1


@pytest.mark.asyncio
async def test_keyword_filter_relaxed_when_no_exact_match():
    class Repo(FakeVendorRepository):
        async def vector_search(self, vector, **kwargs):
            self.vector_calls.append(kwargs)
            if kwargs.get("keyword") is not None:
                return []
            return [_vendor_doc("RELAXED", lat=-7.26, lon=112.75)]

    repo = Repo()
    service = RetrievalService(repo, FakeEmbedder())
    raw, metadata = await service.retrieve_internal(_request())

    assert metadata["keyword_filter_relaxed"] is True
    assert len(repo.vector_calls) == 2
    assert repo.vector_calls[1]["keyword"] is None
    assert [doc["id"] for doc in raw] == ["RELAXED"]


@pytest.mark.asyncio
async def test_mongodb_failure_propagates_from_retrieval():
    class DownRepo(FakeVendorRepository):
        async def vector_search(self, vector, **kwargs):
            raise ConnectionError("MongoDB down")

        async def find_nearby(self, *args, **kwargs):
            raise ConnectionError("MongoDB down")

    service = RetrievalService(DownRepo(), FakeEmbedder())
    with pytest.raises(ConnectionError):
        await service.retrieve_internal(_request())


def test_normalize_and_dedupe_internal_over_external():
    internal = _vendor_doc("V1", place_id="place-same")
    external_same_place = {
        **_vendor_doc("EXT-1", place_id="place-same"),
        "source": "google_places",
    }
    external_new = {
        "id": "EXT-2",
        "keyword": "sarung",
        "nama_toko": "Aisyah Sarung Premium",
        "source": "google_places",
        "place_id": "place-new",
        "location": {"latitude": -7.255, "longitude": 112.75},  # tanpa geo
        "business_status": "OPERATIONAL",
        "types": ["clothing_store"],
    }
    invalid = {"id": "BAD", "source": "internal_db"}

    unique, metadata = normalize_candidates(
        [internal, external_same_place, external_new, invalid]
    )

    assert [v["id"] for v in unique] == ["V1", "EXT-2"]
    assert metadata["normalized_count"] == 2
    assert metadata["duplicate_count"] == 1
    assert metadata["invalid_count"] == 1
    # GeoJSON selalu [longitude, latitude].
    assert unique[1]["location"]["geo"]["coordinates"] == [112.75, -7.255]
    assert unique[1]["business_status"] == "OPERATIONAL"
    assert unique[1]["types"] == ["clothing_store"]


def test_dedupe_same_vendor_id_with_different_place_id():
    first = _vendor_doc("V1", place_id="place-a")
    second = _vendor_doc("V1", place_id="place-b")
    unique, metadata = normalize_candidates([first, second])
    assert len(unique) == 1
    assert metadata["duplicate_count"] == 1
