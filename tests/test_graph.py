from datetime import datetime, timezone

import pytest

from app.config import get_settings
from app.graph.builder import build_discovery_graph, build_graph
from app.graph.deps import GraphDependencies
from app.graph.nodes.synthesis import (
    _build_fallback_explanation,
    build_synthesis_payload,
)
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


def make_deps(
    vendor_repo,
    *,
    discovery=None,
    business=None,
    product=None,
    shipping=None,
    synthesis=None,
    review_summarizer=None,
    curation_repo=None,
):
    return GraphDependencies(
        settings=get_settings(),
        vendor_repository=vendor_repo,
        curation_repository=curation_repo or FakeCurationRepository(),
        curation_service=CurationService(model_loader),
        ranking_service=RankingService(model_loader),
        embedding_service=FakeEmbedder(),
        discover_external=discovery,
        business_enrichment=business,
        product_enrichment=product,
        shipping_enrichment=shipping,
        synthesis=synthesis,
        review_summarizer=review_summarizer,
    )


async def invoke_graph(request, deps, request_id="req-test"):
    graph = build_graph()
    return await graph.ainvoke(
        {"request": request, "request_id": request_id},
        config={"configurable": {"deps": deps}, "recursion_limit": 30},
    )


async def invoke_discovery_graph(request, deps, request_id="req-discovery"):
    graph = build_discovery_graph()
    return await graph.ainvoke(
        {"request": request, "request_id": request_id},
        config={"configurable": {"deps": deps}, "recursion_limit": 30},
    )


class ReadOnlyVendorRepository(FakeVendorRepository):
    """Repository internal yang gagal bila flow discovery mencoba menulis vendor."""

    async def upsert_vendor(self, *args, **kwargs):
        raise AssertionError("AI discovery tidak boleh menulis ke koleksi vendors")

    async def update_district(self, *args, **kwargs):
        raise AssertionError("AI discovery tidak boleh menulis ke koleksi vendors")


def external_vendor(index, **overrides):
    base = dict(
        keyword="sarung",
        nama_toko="Aisyah Sarung Premium",
        tipe_toko="Toko Pakaian",
        place_id=f"PLACE{index}",
        source="google_places",
        business_status="OPERATIONAL",
        types=["clothing_store"],
        review=4.9 - index * 0.1,
        review_count=100 - index,
        review_user=[
            {
                "nama": f"Reviewer {index}",
                "foto_profil": None,
                "rating": 5,
                "isi_review": f"Ulasan terbaru vendor {index}.",
                "tanggal_review": "2026-12-10T04:20:00Z",
                "foto_ulasan": None,
            }
        ],
        lat=-7.26 - index * 0.001,
        lon=112.75 + index * 0.001,
    )
    base.update(overrides)
    return valid_vendor(f"gp:PLACE{index}", **base)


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
    curation_repo = FakeCurationRepository()
    deps = make_deps(
        repo,
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
        curation_repo=curation_repo,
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
    assert response["explanation"]["summary"] == (
        "Aisyah Sarung Premium menjadi rekomendasi utama (peringkat 1 dari 2); "
        "data produknya sudah lengkap dan cocok dengan permintaan. "
        "Seluruh vendor dalam daftar memiliki data produk yang sudah lengkap."
    )
    assert "peringkat 1 dari 2" in response["explanation"]["vendor_explanations"][0]
    assert "rating Google Maps 4,8 dari 100 ulasan" in (
        response["explanation"]["vendor_explanations"][0]
    )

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
    assert "final_response" in state
    assert "build_response" in node_names(state)


@pytest.mark.asyncio
async def test_graph_main_flow_never_calls_external_discovery():
    repo = FakeVendorRepository(
        [
            valid_vendor("V1", place_id="place-shared", review=4.9, review_count=80),
            invalid_vendor("V2", place_id="place-invalid"),
        ]
    )
    discovery_calls = []

    async def discovery(*, request, needed, valid_count):
        discovery_calls.append({"needed": needed, "valid_count": valid_count})
        return [external_vendor(1)]

    deps = make_deps(repo, discovery=discovery)

    state = await invoke_graph(make_request(top_k=3), deps)
    response = state["final_response"]

    # Internal VALID = 1 < target 3: tetap tanpa fallback Google Places.
    assert discovery_calls == []
    assert state["fallback_executed"] is False
    assert "discover_external_vendors" not in node_names(state)
    assert node_names(state) == [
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
    # Ranking seadanya atas vendor internal yang VALID.
    assert [r["vendor_id"] for r in response["recommendations"]] == ["V1"]
    assert response["status"] == "partial_success"
    assert response["metadata"]["fallback_executed"] is False


@pytest.mark.asyncio
async def test_graph_main_flow_zero_valid_returns_no_recommendation_without_discovery():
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
        return [external_vendor(1, keyword="kardus bekas")]

    deps = make_deps(repo, discovery=discovery)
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

    assert discovery_calls == []
    assert response["status"] == "no_recommendation"
    assert response["recommendations"] == []
    assert response["explanation"] is None
    assert "discover_external_vendors" not in node_names(state)
    assert "rank_vendors" not in node_names(state)
    assert "enrich_stage_a" not in node_names(state)
    assert node_names(state) == [
        "validate_request",
        "retrieve_internal_vendors",
        "normalize_candidates",
        "curate_vendors",
        "build_response",
    ]

    by_id = {c["vendor_id"]: c for c in state["curated_vendors"]}
    assert by_id["BAD-INTERNAL"]["status"] == "INVALID"
    assert by_id["BAD-INTERNAL"]["model_version"] == "1.0.0"
    assert state["valid_vendors"] == []


@pytest.mark.asyncio
async def test_discovery_graph_runs_full_external_pipeline_without_vendor_writes():
    repo = ReadOnlyVendorRepository()
    discovery_calls = []

    async def discovery(*, request, needed, valid_count):
        discovery_calls.append({"needed": needed, "valid_count": valid_count})
        return [external_vendor(1), external_vendor(2), external_vendor(3)]

    deps = make_deps(
        repo,
        discovery=discovery,
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
    )

    state = await invoke_discovery_graph(make_request(top_k=3), deps)
    response = state["final_response"]

    assert discovery_calls == [{"needed": 3, "valid_count": 0}]
    assert state["fallback_executed"] is True
    assert node_names(state) == [
        "validate_request",
        "discover_external_vendors",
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
    # Sumber hanya eksternal: tidak ada vector/geo search internal.
    assert repo.vector_calls == []
    assert repo.geo_calls == []
    assert response["status"] == "success"
    assert [r["rank"] for r in response["recommendations"]] == [1, 2, 3]
    assert {r["vendor_id"] for r in response["recommendations"]} == {
        "gp:PLACE1",
        "gp:PLACE2",
        "gp:PLACE3",
    }
    assert response["metadata"]["fallback_executed"] is True
    assert state["curation_metadata"]["valid_count"] == 3


@pytest.mark.asyncio
async def test_discovery_graph_unconfigured_provider_returns_no_recommendation():
    repo = ReadOnlyVendorRepository()
    deps = make_deps(repo, discovery=None)

    state = await invoke_discovery_graph(make_request(top_k=3), deps)
    response = state["final_response"]

    assert response["status"] == "no_recommendation"
    assert response["recommendations"] == []
    assert node_names(state) == [
        "validate_request",
        "discover_external_vendors",
        "normalize_candidates",
        "curate_vendors",
        "build_response",
    ]
    assert state["retrieval_metadata"]["discovery"]["status"] == "not_configured"
    assert state["errors"][0]["type"] == "provider_not_configured"


@pytest.mark.asyncio
async def test_discovery_graph_validation_error_skips_discovery():
    calls = []

    async def discovery(*, request, needed, valid_count):
        calls.append(needed)
        return []

    deps = make_deps(FakeVendorRepository(), discovery=discovery)
    request = make_request(top_k=3)
    request["weights"] = {"distance": 0.9, "rating": 0.9, "review_count": 0.9}

    state = await invoke_discovery_graph(request, deps)
    response = state["final_response"]

    assert calls == []
    assert response["status"] == "validation_error"
    assert response["recommendations"] == []
    assert node_names(state) == ["validate_request", "build_response"]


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
    assert fail_response["explanation"]["summary"].startswith(
        "Aisyah Sarung Premium menjadi rekomendasi utama (peringkat 1 dari 2)"
    )
    assert any(
        "Penjelasan disusun otomatis" in item
        for item in fail_response["explanation"]["limitations"]
    )
    assert fail_response["explanation"]["vendor_explanations"]
    error_types = [e["type"] for e in fail_response["metadata"]["errors"]]
    assert "synthesis_failed" in error_types
    assert fail_state["synthesis_metadata"]["source"] == "deterministic_fallback"
    assert fail_state["enrichment_metadata"]["invariant_passed"] is True


def test_synthesis_payload_uses_vendor_distance_and_natural_fallback_reason():
    state = {
        "request_id": "req-fallback",
        "request": {"product": {"keyword": "sarung"}, "language": "id"},
        "selected_vendors": [
            {
                "vendor_id": "V1",
                "rank": 1,
                "ranking_score": 0.9,
                "distance_km": 3.8,
                "vendor": {
                    "nama_toko": "Surya Baru",
                    "jarak": 4.68,
                    "review": 4.9,
                    "review_count": 190,
                    "review_user": None,
                },
            }
        ],
        "business_enrichment_results": {},
        "product_enrichment_results": {
            "V1": {"match_status": "partially_matched"}
        },
        "shipping_results": {"V1": {"status": "available", "rates": []}},
    }
    payload = build_synthesis_payload(state)
    assert payload["recommendations"][0]["distance_km"] == 4.68

    explanation = _build_fallback_explanation(payload)
    reason = explanation["vendor_explanations"][0]
    assert explanation["summary"].startswith(
        "Surya Baru menjadi rekomendasi utama (peringkat 1)"
    )
    assert "data produknya baru cocok sebagian" in explanation["summary"]
    assert "4,68 km" in reason
    assert "3.8" not in reason and "3,8" not in reason
    assert "peringkat 1" in reason
    assert "skor" not in reason.lower()
    assert "partially_matched" not in reason
    assert "not_found" not in reason
    assert "data produknya baru cocok sebagian" in reason.lower()
    assert "4,9" in reason and "190 ulasan" in reason
    assert len([s for s in reason.split(". ") if s.strip()]) <= 2

    payload["recommendations"][0]["product_enrichment"] = {
        "match_status": "not_found"
    }
    reason_not_found = _build_fallback_explanation(payload)["vendor_explanations"][0]
    assert "data produknya belum ditemukan" in reason_not_found.lower()
    assert "not_found" not in reason_not_found

    # match_status matched tanpa field lengkap tidak boleh disebut lengkap.
    payload["recommendations"][0]["product_enrichment"] = {
        "match_status": "matched",
        "matched_product_name": "Sarung Katun",
        "unit_price": None,
        "weight_per_unit_gram": 300.0,
        "stock_status": "tersedia",
    }
    incomplete_reason = _build_fallback_explanation(payload)["vendor_explanations"][0]
    assert "data produknya belum lengkap" in incomplete_reason.lower()
    assert "sudah lengkap" not in incomplete_reason.lower()


@pytest.mark.asyncio
async def test_graph_llm_cannot_regenerate_ranking_rating_or_distance():
    docs = [
        valid_vendor("V1", review=4.8, review_count=100, jarak=2.4),
        valid_vendor(
            "V2",
            nama_toko="Toko Handuk Sumber",
            review=4.2,
            review_count=10,
            lon=112.80,
        ),
    ]

    async def misleading_synthesis(*, payload, language):
        return {
            "summary": "Toko fiktif peringkat 9 dengan rating 1,0 dan jarak 99 km.",
            "vendor_explanations": [
                "Rating 1,0 dan jarak 99 km." for _ in payload["recommendations"]
            ],
            "limitations": ["Catatan batas dari LLM."],
        }

    deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=misleading_synthesis,
    )
    state = await invoke_graph(make_request(top_k=2), deps, request_id="grounded-llm")
    response = state["final_response"]
    explanation = response["explanation"]

    assert response["status"] == "success"
    assert state["synthesis_metadata"]["source"] == "llm"
    assert explanation["summary"].startswith(
        "Aisyah Sarung Premium menjadi rekomendasi utama (peringkat 1 dari 2)"
    )
    assert "Toko fiktif" not in explanation["summary"]
    assert "99 km" not in explanation["summary"]
    assert "1,0" not in explanation["summary"]
    first_reason = explanation["vendor_explanations"][0]
    assert "peringkat 1 dari 2" in first_reason
    assert "rating Google Maps 4,8 dari 100 ulasan" in first_reason
    # Jarak yang ditampilkan mengikuti koordinat user (bukan kolom jarak statis 2.4).
    assert "berjarak 0,362 km dari lokasi Anda" in first_reason
    assert "99 km" not in first_reason
    assert "1,0" not in first_reason
    assert explanation["limitations"] == ["Catatan batas dari LLM."]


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
async def test_graph_review_summary_is_per_vendor_and_hides_raw_reviews():
    docs = [
        valid_vendor(
            "V1",
            review=4.6,
            review_count=2,
            review_user=[
                {
                    "nama": "Aisyah",
                    "rating": 5,
                    "isi_review": "Pelayanan ramah, harga murah.",
                    "tanggal_review": "2026-01-01T00:00:00Z",
                },
                {
                    "nama": "Budi",
                    "rating": 4,
                    "isi_review": "Barang lengkap.",
                    "tanggal_review": "2026-01-02T00:00:00Z",
                },
            ],
        ),
        valid_vendor(
            "V2",
            nama_toko="Toko Handuk Sumber",
            tipe_toko="Grosir",
            review=4.2,
            review_count=0,
            review_user=None,
            lon=112.80,
        ),
    ]
    seen = {}

    async def summarize_reviews(*, vendors, language, request_id=None):
        seen["vendors"] = vendors
        seen["language"] = language
        seen["request_id"] = request_id
        return {
            "V1": "Pelanggan memuji pelayanan ramah, harga murah, dan barang lengkap.",
            "V2": "Kesimpulan karangan yang tidak boleh dipakai.",
        }

    deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
        review_summarizer=summarize_reviews,
    )
    state = await invoke_graph(make_request(top_k=2), deps, request_id="review-1")
    response = state["final_response"]

    assert response["status"] == "success"
    by_id = {item["vendor_id"]: item for item in response["recommendations"]}
    v1_vendor = by_id["V1"]["vendor"]
    v2_vendor = by_id["V2"]["vendor"]
    assert "review_user" not in v1_vendor
    assert "review_user" not in v2_vendor
    assert v1_vendor["review"] == 4.6
    assert v1_vendor["review_count"] == 2
    assert v1_vendor["review_summary"].startswith("Pelanggan memuji")
    assert v2_vendor["review"] == 4.2
    assert "belum tersedia" in v2_vendor["review_summary"]
    assert "tidak boleh dipakai" not in v2_vendor["review_summary"]
    assert seen["language"] == "id"
    assert seen["request_id"] == "review-1"
    sent_by_id = {item["vendor_id"]: item for item in seen["vendors"]}
    assert sent_by_id["V1"]["reviews"][0]["isi_review"] == "Pelayanan ramah, harga murah."
    assert sent_by_id["V2"]["reviews"] == []
    # Data lain di objek vendor tetap utuh.
    assert v1_vendor["nama_toko"] == "Aisyah Sarung Premium"
    assert v1_vendor["source"] == "internal_db"
    assert v1_vendor["keyword"] == "sarung"


@pytest.mark.asyncio
async def test_graph_review_summary_failure_keeps_status_and_notes():
    docs = [
        valid_vendor(
            "V1",
            review_user=[{"nama": "A", "rating": 5, "isi_review": "Mantap."}],
        ),
    ]

    async def failing_summarizer(*, vendors, language, request_id=None):
        raise RuntimeError("LLM ringkasan down")

    deps = make_deps(
        FakeVendorRepository(docs),
        business=business_success,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
        review_summarizer=failing_summarizer,
    )
    state = await invoke_graph(make_request(top_k=1), deps)
    response = state["final_response"]

    assert response["status"] == "success"
    vendor = response["recommendations"][0]["vendor"]
    assert "review_user" not in vendor
    assert "belum dapat dibuat" in vendor["review_summary"]
    assert response["metadata"]["error_count"] == 0


@pytest.mark.asyncio
async def test_graph_review_summary_uses_places_reviews_from_business_enrichment():
    docs = [
        valid_vendor(
            "gp:PLACE1",
            keyword="kardus",
            nama_toko="Toko Kardus Google",
            place_id="PLACE1",
            source="google_places",
            business_status="OPERATIONAL",
            types=["store"],
            review_user=None,
        ),
    ]

    async def business_with_reviews(*, vendor, request):
        data = await business_success(vendor=vendor, request=request)
        data["reviews"] = [
            {"nama": "A", "rating": 5, "isi_review": "Kardus tebal dan cepat."}
        ]
        return data

    seen = {}

    async def summarize_reviews(*, vendors, language, request_id=None):
        seen["vendors"] = vendors
        return {item["vendor_id"]: "Pelanggan memuji kardus tebal dan pengiriman cepat." for item in vendors}

    deps = make_deps(
        FakeVendorRepository(docs),
        business=business_with_reviews,
        product=product_success,
        shipping=shipping_success,
        synthesis=synthesis_success,
        review_summarizer=summarize_reviews,
    )
    request = make_request(top_k=1)
    request["product"] = {
        "category": "kardus",
        "keyword": "kardus",
        "specifications": {},
        "quantity": 1,
        "unit": "pcs",
    }
    state = await invoke_graph(request, deps)
    response = state["final_response"]

    assert response["status"] == "success"
    vendor = response["recommendations"][0]["vendor"]
    assert vendor["review_summary"] == (
        "Pelanggan memuji kardus tebal dan pengiriman cepat."
    )
    sent = {item["vendor_id"]: item for item in seen["vendors"]}
    assert sent["gp:PLACE1"]["reviews"][0]["isi_review"] == "Kardus tebal dan cepat."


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


@pytest.mark.asyncio
async def test_graph_retrieval_failure_returns_processing_error():
    deps = make_deps(FailingVendorRepository())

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
