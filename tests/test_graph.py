from datetime import datetime, timezone

import pytest

from app.config import get_settings
from app.graph.builder import build_graph
from app.graph.deps import GraphDependencies
from app.models.model_loader import model_loader
from app.services.curation_service import CurationService
from app.services.ranking_service import RankingService

NOW = datetime.now(timezone.utc).isoformat()


@pytest.fixture(scope="module", autouse=True)
def _load_models():
    model_loader.load()
    assert model_loader.curation_ready
    assert model_loader.ranking_ready


def vendor_doc(
    vendor_id,
    *,
    keyword="sarung",
    tipe_toko="Toko Pakaian",
    nama_toko="Aisyah Sarung Premium",
    lat=-7.26,
    lon=112.75,
    review=4.5,
    review_count=20,
    place_id=None,
    source="internal_db",
    **extra,
):
    return {
        "id": vendor_id,
        "keyword": keyword,
        "nama_toko": nama_toko,
        "tipe_toko": tipe_toko,
        "keakuratan": None,
        "jarak": None,
        "review": review,
        "review_count": review_count,
        "review_user": None,
        "jam_buka": None,
        "website": None,
        "telephone": None,
        "link_gmaps": None,
        "place_id": place_id,
        "source": source,
        "location": {"latitude": lat, "longitude": lon},
        **extra,
    }


def valid_vendor(vendor_id, **overrides):
    base = dict(
        vendor_id=vendor_id,
        keyword="sarung",
        tipe_toko="Toko Pakaian",
        nama_toko="Aisyah Sarung Premium",
    )
    base.update(overrides)
    return vendor_doc(**base)


def invalid_vendor(vendor_id, **overrides):
    base = dict(
        vendor_id=vendor_id,
        keyword="kardus bekas",
        tipe_toko="Toko",
        nama_toko="Toko Pelangi",
    )
    base.update(overrides)
    return vendor_doc(**base)


def make_request(**overrides):
    base = {
        "product": {
            "category": "sarung",
            "keyword": "sarung",
            "specifications": {},
            "quantity": 2,
            "unit": "pcs",
        },
        "user_location": {"latitude": -7.2575, "longitude": 112.7521},
        "max_distance_km": 25.0,
        "top_k": 2,
        "weights": {"distance": 0.4, "rating": 0.3, "review_count": 0.3},
        "shipping": {"enabled": True},
        "language": "id",
    }
    base.update(overrides)
    return base


class FakeEmbedder:
    async def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class FakeVendorRepository:
    def __init__(self, docs=None):
        self.docs = docs or []
        self.vector_calls = []
        self.geo_calls = []

    async def vector_search(self, vector, **kwargs):
        self.vector_calls.append(kwargs)
        return list(self.docs)

    async def find_nearby(self, *args, **kwargs):
        self.geo_calls.append(kwargs)
        return list(self.docs)


class FailingVendorRepository:
    async def vector_search(self, *args, **kwargs):
        raise ConnectionError("MongoDB Atlas tidak dapat dijangkau")

    async def find_nearby(self, *args, **kwargs):
        raise ConnectionError("MongoDB Atlas tidak dapat dijangkau")


class FakeCurationRepository:
    def __init__(self):
        self.rows = []

    async def upsert_evaluation(self, **kwargs):
        self.rows.append(kwargs)
        return kwargs


class FakeLogRepository:
    def __init__(self):
        self.calls = []

    async def update_result(self, **kwargs):
        self.calls.append(kwargs)


def make_deps(
    vendor_repo,
    *,
    discovery=None,
    business=None,
    product=None,
    shipping=None,
    synthesis=None,
    curation_repo=None,
    log_repo=None,
):
    return GraphDependencies(
        settings=get_settings(),
        vendor_repository=vendor_repo,
        curation_repository=curation_repo or FakeCurationRepository(),
        log_repository=log_repo or FakeLogRepository(),
        curation_service=CurationService(model_loader),
        ranking_service=RankingService(model_loader),
        embedding_service=FakeEmbedder(),
        discover_external=discovery,
        business_enrichment=business,
        product_enrichment=product,
        shipping_enrichment=shipping,
        synthesis=synthesis,
    )


async def invoke_graph(request, deps, request_id="req-test"):
    graph = build_graph()
    return await graph.ainvoke(
        {"request": request, "request_id": request_id},
        config={"configurable": {"deps": deps}, "recursion_limit": 30},
    )


def signature(response):
    return [
        (item["vendor_id"], item["rank"], item["ranking_score"])
        for item in response["recommendations"]
    ]


def node_names(state):
    return [entry["node"] for entry in state["execution_trace"]]


# ----------------------------------------------------------------- providers
async def business_success(*, vendor, request):
    return {
        "status": "success",
        "formatted_address": "Jl. Contoh No. 1, Surabaya",
        "phone": "+6231000000",
        "website": "https://example.com",
        "opening_hours": ["Senin 08:00-17:00"],
        "business_status": "OPERATIONAL",
        "district_code": "3578",
        "district_name": "Sukolilo",
        "provenance": {
            "source_type": "internal_db",
            "retrieved_at": NOW,
            "confidence": 0.8,
        },
    }


async def product_success(*, vendor, request):
    return {
        "match_status": "matched",
        "matched_product_name": "Sarung Katun",
        "unit_price": 50000.0,
        "currency": "IDR",
        "unit": "pcs",
        "min_order_qty": 1,
        "weight_per_unit_gram": 300.0,
        "extracted_specs": {"bahan": "katun"},
        "stock_status": "tersedia",
        "missing_fields": [],
        "provenance": {
            "source_type": "vendor_website",
            "source_url": "https://example.com/produk",
            "retrieved_at": NOW,
            "confidence": 0.9,
        },
    }


async def shipping_success(*, vendor, request, business, product):
    return {
        "status": "available",
        "quote_id": f"Q-{vendor['vendor_id']}",
        "provider": "api_co_id",
        "rates": [
            {
                "courier_code": "JNE",
                "courier_name": "JNE",
                "service_code": "REG",
                "service_name": "Reguler",
                "etd": "2-3 hari",
                "price": 12000.0,
                "total_price": 12000.0,
            }
        ],
        "quoted_at": NOW,
    }


async def synthesis_success(*, payload, language):
    assert language == "id"
    assert payload["recommendations"], "synthesis hanya menerima vendor terpilih"
    return {
        "summary": "Ringkasan LLM atas vendor terpilih.",
        "vendor_explanations": ["Penjelasan vendor." for _ in payload["recommendations"]],
        "limitations": [],
    }


# --------------------------------------------------------------------- tests
@pytest.mark.asyncio
async def test_graph_success_end_to_end():
    repo = FakeVendorRepository(
        [
            valid_vendor("V1", review=4.8, review_count=100, lon=112.75),
            valid_vendor(
                "V2",
                nama_toko="Toko Handuk Sumber",
                tipe_toko="Grosir",
                review=4.2,
                review_count=10,
                lon=112.80,
            ),
        ]
    )
    log_repo = FakeLogRepository()
    curation_repo = FakeCurationRepository()
    deps = make_deps(
        repo,
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
        curation_repo=curation_repo,
        log_repo=log_repo,
    )

    state = await invoke_graph(make_request(top_k=2), deps)
    response = state["final_response"]

    assert response["status"] == "success"
    assert response["request_id"] == "req-test"
    assert len(response["recommendations"]) == 2
    assert [r["rank"] for r in response["recommendations"]] == [1, 2]
    scores = [r["ranking_score"] for r in response["recommendations"]]
    assert scores == sorted(scores, reverse=True)
    first = response["recommendations"][0]
    assert first["vendor_id"] == "V1"
    assert first["curation_status"] == "VALID"
    assert first["business_enrichment"]["status"] == "success"
    assert first["product_enrichment"]["match_status"] == "matched"
    assert first["product_enrichment"]["unit_price"] == 50000.0
    assert first["shipping"]["status"] == "available"
    assert first["shipping"]["rates"][0]["price"] == 12000.0
    assert response["explanation"]["summary"] == "Ringkasan LLM atas vendor terpilih."

    expected_nodes = [
        "validate_request",
        "retrieve_internal_vendors",
        "normalize_candidates",
        "curate_vendors",
        "rank_vendors",
        "freeze_recommendations",
        "enrich_stage_a",
        "enrich_stage_b_shipping",
        "validate_enrichment",
        "synthesize_response",
        "build_response",
    ]
    assert node_names(state) == expected_nodes
    assert "discover_external_vendors" not in node_names(state)
    assert state["enrichment_metadata"]["invariant_passed"] is True
    assert state["enrichment_metadata"]["all_tasks_success"] is True
    assert state["ranking_metadata"]["frozen"] is True
    assert state["ranking_metadata"]["model_version"] == "2.0.0-ready2use"
    assert len(curation_repo.rows) == 2
    assert log_repo.calls[0]["status"] == "completed"
    assert log_repo.calls[0]["response"]["status"] == "success"


@pytest.mark.asyncio
async def test_graph_fallback_runs_once_and_dedupes_against_internal():
    repo = FakeVendorRepository(
        [
            valid_vendor("V1", place_id="place-shared", review=4.9, review_count=80),
            invalid_vendor("V2", place_id="place-invalid"),
        ]
    )
    discovery_calls = []

    async def discovery(*, request, needed, valid_count):
        discovery_calls.append({"needed": needed, "valid_count": valid_count})
        return [
            # Duplikat id + place_id dari kandidat internal.
            valid_vendor(
                "V1",
                place_id="place-shared",
                source="google_places",
                business_status="OPERATIONAL",
                types=["clothing_store"],
            ),
            # Id berbeda tapi place_id sama -> tetap duplikat.
            valid_vendor("EXT-DUP", place_id="place-shared", source="google_places"),
            # Kandidat eksternal baru yang VALID.
            valid_vendor(
                "EXT-NEW",
                place_id="place-new",
                source="google_places",
                business_status="OPERATIONAL",
                types=["clothing_store"],
                review=4.6,
                review_count=40,
                lat=-7.265,
                lon=112.755,
            ),
        ]

    curation_repo = FakeCurationRepository()
    deps = make_deps(repo, discovery=discovery, curation_repo=curation_repo)

    state = await invoke_graph(make_request(top_k=3), deps)
    response = state["final_response"]

    # Internal VALID = 1 < target 3 -> fallback satu kali; hasil akhir 2 VALID.
    assert len(discovery_calls) == 1
    assert discovery_calls[0] == {"needed": 2, "valid_count": 1}
    assert state["fallback_executed"] is True
    assert response["status"] == "partial_success"
    assert [r["vendor_id"] for r in response["recommendations"]] == ["V1", "EXT-NEW"]
    assert response["metadata"]["fallback_executed"] is True

    # Deduplikasi: V1 dan EXT-DUP tidak menambah identitas.
    normalization = state["retrieval_metadata"]["normalization"]
    assert normalization["duplicate_count"] == 2
    assert normalization["normalized_count"] == 3
    candidate_ids = [c["id"] for c in state["candidates"]]
    assert sorted(candidate_ids) == ["EXT-NEW", "V1", "V2"]

    # Loop kedua hanya mengevaluasi kandidat baru; vendor lama cache-hit.
    assert node_names(state).count("normalize_candidates") == 2
    assert node_names(state).count("curate_vendors") == 2
    assert state["curation_metadata"]["evaluated_now"] == 1
    assert state["curation_metadata"]["cache_hits"] == 2
    assert state["curation_metadata"]["valid_count"] == 2
    assert len(curation_repo.rows) == 3
    assert len(state["curated_vendors"]) == 3


@pytest.mark.asyncio
async def test_graph_zero_valid_after_fallback_returns_no_recommendation():
    repo = FakeVendorRepository(
        [
            vendor_doc(
                "BAD-INTERNAL",
                keyword="kardus bekas",
                tipe_toko="Toko",
                nama_toko="Toko Pelangi",
            )
        ]
    )
    discovery_calls = []

    async def discovery(*, request, needed, valid_count):
        discovery_calls.append(needed)
        # Kandidat Google Places tanpa atribut teks inti -> external-rule-v1.
        return [
            {
                "id": "EXT-1",
                "keyword": "",
                "nama_toko": "",
                "source": "google_places",
                "place_id": "place-empty",
                "location": {"latitude": -7.26, "longitude": 112.75},
                "business_status": "OPERATIONAL",
                "types": ["store"],
            }
        ]

    log_repo = FakeLogRepository()
    deps = make_deps(repo, discovery=discovery, log_repo=log_repo)
    request = make_request(top_k=2)
    request["product"] = {
        "category": "kardus bekas",
        "keyword": "kardus bekas",
        "specifications": {},
        "quantity": 1,
        "unit": "pcs",
    }

    state = await invoke_graph(request, deps)
    response = state["final_response"]

    assert len(discovery_calls) == 1
    assert response["status"] == "no_recommendation"
    assert response["recommendations"] == []
    assert response["explanation"] is None
    assert "rank_vendors" not in node_names(state)
    assert "enrich_stage_a" not in node_names(state)
    assert node_names(state)[-1] == "build_response"
    assert log_repo.calls[0]["status"] == "completed"

    by_id = {c["vendor_id"]: c for c in state["curated_vendors"]}
    assert by_id["BAD-INTERNAL"]["status"] == "INVALID"
    assert by_id["EXT-1"]["status"] == "UNCERTAIN"
    assert by_id["EXT-1"]["model_version"] == "external-rule-v1"
    assert by_id["EXT-1"]["confidence"] == 0.5
    assert state["valid_vendors"] == []


@pytest.mark.asyncio
async def test_graph_synthesis_failure_keeps_ranking_and_returns_partial_success():
    docs = [
        valid_vendor("V1", review=4.8, review_count=100),
        valid_vendor(
            "V2",
            nama_toko="Toko Handuk Sumber",
            tipe_toko="Grosir",
            review=4.2,
            review_count=10,
            lon=112.80,
        ),
    ]

    async def failing_synthesis(*, payload, language):
        raise RuntimeError("kuota LLM habis")

    ok_deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
    )
    fail_deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=failing_synthesis,
    )

    ok_state = await invoke_graph(make_request(top_k=2), ok_deps, request_id="ok")
    fail_state = await invoke_graph(make_request(top_k=2), fail_deps, request_id="fail")
    ok_response = ok_state["final_response"]
    fail_response = fail_state["final_response"]

    assert ok_response["status"] == "success"
    assert fail_response["status"] == "partial_success"
    # Invariant: ranking identik walau synthesis gagal.
    assert signature(fail_response) == signature(ok_response)
    assert fail_response["explanation"] is not None
    assert fail_response["explanation"]["summary"].startswith("2 vendor direkomendasikan")
    assert any(
        "Penjelasan disusun otomatis" in item
        for item in fail_response["explanation"]["limitations"]
    )
    assert fail_response["explanation"]["vendor_explanations"]
    error_types = [e["type"] for e in fail_response["metadata"]["errors"]]
    assert "synthesis_failed" in error_types
    assert fail_state["synthesis_metadata"]["source"] == "deterministic_fallback"
    assert fail_state["enrichment_metadata"]["invariant_passed"] is True


@pytest.mark.asyncio
async def test_graph_enrichment_failure_isolated_per_vendor():
    docs = [
        valid_vendor("V1", review=4.8, review_count=100),
        valid_vendor(
            "V2",
            nama_toko="Toko Handuk Sumber",
            tipe_toko="Grosir",
            review=4.2,
            review_count=10,
            lon=112.80,
        ),
    ]

    async def product_flaky(*, vendor, request):
        if vendor["id"] == "V1":
            raise TimeoutError("website V1 timeout")
        return await product_success(vendor=vendor, request=request)

    baseline_deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
    )
    flaky_deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_flaky,
        shipping=shipping_success,
        synthesis=synthesis_success,
    )

    baseline = (await invoke_graph(make_request(top_k=2), baseline_deps))["final_response"]
    state = await invoke_graph(make_request(top_k=2), flaky_deps)
    response = state["final_response"]

    assert baseline["status"] == "success"
    assert response["status"] == "partial_success"
    assert signature(response) == signature(baseline)
    by_id = {r["vendor_id"]: r for r in response["recommendations"]}
    assert set(by_id) == {"V1", "V2"}
    assert by_id["V1"]["product_enrichment"]["match_status"] == "not_found"
    assert by_id["V1"]["product_enrichment"]["unit_price"] is None
    assert "product_enrichment_unavailable" in by_id["V1"]["product_enrichment"]["missing_fields"]
    assert by_id["V2"]["product_enrichment"]["match_status"] == "matched"
    assert by_id["V1"]["business_enrichment"]["status"] == "success"
    assert by_id["V2"]["shipping"]["status"] == "available"
    assert state["enrichment_metadata"]["invariant_passed"] is True
    assert state["enrichment_metadata"]["all_tasks_success"] is False


@pytest.mark.asyncio
async def test_graph_validation_error_routes_directly_to_build_response():
    deps = make_deps(FakeVendorRepository([valid_vendor("V1")]))
    request = make_request()
    request["weights"] = {"distance": 0.9, "rating": 0.9, "review_count": 0.9}

    state = await invoke_graph(request, deps)
    response = state["final_response"]

    assert response["status"] == "validation_error"
    assert response["recommendations"] == []
    assert node_names(state) == ["validate_request", "build_response"]
    assert state["errors"][0]["type"] == "validation_error"
    assert deps.log_repository.calls[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_graph_retrieval_failure_returns_processing_error():
    deps = make_deps(FailingVendorRepository())
    log_repo = deps.log_repository

    state = await invoke_graph(make_request(), deps)
    response = state["final_response"]

    assert response["status"] == "processing_error"
    assert response["recommendations"] == []
    assert node_names(state) == [
        "validate_request",
        "retrieve_internal_vendors",
        "build_response",
    ]
    assert state["errors"][0]["type"] == "processing_error"
    assert "MongoDB Atlas" in state["errors"][0]["message"]
    assert log_repo.calls[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_graph_shipping_failure_still_returns_recommendations():
    docs = [valid_vendor("V1")]

    async def shipping_down(*, vendor, request, business, product):
        raise ConnectionError("provider pengiriman down")

    deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_down,
        synthesis=synthesis_success,
    )
    state = await invoke_graph(make_request(top_k=1), deps)
    response = state["final_response"]

    assert response["status"] == "partial_success"
    assert len(response["recommendations"]) == 1
    assert response["recommendations"][0]["shipping"]["status"] == "failed"
    assert response["recommendations"][0]["shipping"]["reason"] == "ConnectionError"
    assert state["enrichment_metadata"]["invariant_passed"] is True


@pytest.mark.asyncio
async def test_graph_shipping_not_requested_is_not_treated_as_failure():
    docs = [valid_vendor("V1")]
    deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=None,
        synthesis=synthesis_success,
    )
    request = make_request(top_k=1)
    request["shipping"] = {"enabled": False}
    state = await invoke_graph(request, deps)
    response = state["final_response"]

    assert response["status"] == "success"
    assert response["recommendations"][0]["shipping"]["status"] == "not_requested"
    assert state["enrichment_metadata"]["all_tasks_success"] is True
