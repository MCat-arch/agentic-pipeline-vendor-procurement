"""Test timeout berbasis Settings & total budget tahap enrichment (docs/04 §2)."""

import asyncio
import time
from types import SimpleNamespace

from app.graph.nodes import enrichment as enrichment_nodes
from app.tools.district_tool import DistrictTool
from app.tools.places_tool import DETAILS_FIELD_MASK, ESSENTIAL_FIELD_MASK


def _settings(**overrides):
    values = {
        "enrichment_total_budget_sec": 22.0,
        "places_timeout_sec": 8.0,
        "web_search_fetch_timeout_sec": 12.0,
        "llm_extraction_timeout_sec": 10.0,
        "shipping_timeout_sec": 8.0,
        "enrichment_concurrency_limit": 4,
        "shipping_provider": "api_co_id",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _selected_rows(count=3):
    return [
        {
            "vendor_id": f"V{i}",
            "rank": i,
            "ranking_score": 1.0 - i * 0.1,
            "vendor": {"id": f"V{i}", "nama_toko": f"Toko {i}", "location": {}},
        }
        for i in range(1, count + 1)
    ]


def _config(deps):
    return {"configurable": {"deps": deps}}


async def slow_business(*, vendor, request):
    await asyncio.sleep(5)
    return {"status": "success"}


async def slow_product(*, vendor, request):
    await asyncio.sleep(5)
    return {"match_status": "matched"}


async def slow_shipping(**kwargs):
    await asyncio.sleep(5)
    return {"status": "available", "rates": []}


def test_stage_a_respects_total_budget_even_when_tasks_queue():
    deps = SimpleNamespace(
        settings=_settings(enrichment_total_budget_sec=0.12, enrichment_concurrency_limit=1),
        business_enrichment=slow_business,
        product_enrichment=slow_product,
    )
    state = {"selected_vendors": _selected_rows(3), "request": {}, "request_id": "req-budget"}

    started = time.monotonic()
    update = asyncio.run(enrichment_nodes.enrich_stage_a(state, _config(deps)))
    elapsed = time.monotonic() - started

    assert elapsed < 1.0  # jauh di bawah 6 task x 5 detik
    assert update["enrichment_metadata"]["budget"]["total_budget_sec"] == 0.12
    assert update["enrichment_metadata"]["budget"]["deadline_epoch"] > 0
    # Task yang belum sempat dieksekusi / terpotong menjadi status eksplisit.
    assert set(update["business_enrichment_results"]) == {"V1", "V2", "V3"}
    assert any(
        res.get("error_reason") == "TIMEOUT"
        for res in update["business_enrichment_results"].values()
    )


def test_stage_a_uses_settings_timeouts():
    deps = SimpleNamespace(
        settings=_settings(
            enrichment_total_budget_sec=22.0,
            places_timeout_sec=3.0,
            web_search_fetch_timeout_sec=4.0,
            llm_extraction_timeout_sec=2.0,
        )
    )
    budget, business, product = enrichment_nodes._stage_a_timeouts(deps)
    assert budget == 22.0
    assert business == 6.0
    assert product == 6.0


def test_stage_b_skips_explicitly_when_budget_already_exhausted():
    calls = []

    async def shipping(**kwargs):
        calls.append(kwargs)
        return {"status": "available", "rates": []}

    deps = SimpleNamespace(
        settings=_settings(),
        shipping_enrichment=shipping,
    )
    state = {
        "selected_vendors": _selected_rows(2),
        "request": {"shipping": {"enabled": True}},
        "request_id": "req-budget",
        "business_enrichment_results": {},
        "product_enrichment_results": {},
        "enrichment_metadata": {"budget": {"deadline_epoch": time.time() - 1}},
    }

    update = asyncio.run(enrichment_nodes.enrich_stage_b_shipping(state, _config(deps)))

    assert calls == []
    for vendor_id in ("V1", "V2"):
        result = update["shipping_results"][vendor_id]
        assert result["status"] == "skipped"
        assert result["reason"] == "ENRICHMENT_BUDGET_EXCEEDED"


def test_stage_b_honors_settings_shipping_timeout():
    deps = SimpleNamespace(
        settings=_settings(shipping_timeout_sec=0.05, enrichment_total_budget_sec=22.0),
        shipping_enrichment=slow_shipping,
    )
    state = {
        "selected_vendors": _selected_rows(1),
        "request": {"shipping": {"enabled": True}},
        "request_id": "req-ship-timeout",
        "business_enrichment_results": {},
        "product_enrichment_results": {},
    }

    started = time.monotonic()
    update = asyncio.run(enrichment_nodes.enrich_stage_b_shipping(state, _config(deps)))
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    result = update["shipping_results"]["V1"]
    assert result["status"] == "unavailable"
    assert result["reason"] == "TIMEOUT"


def test_places_field_masks_request_fields_used_by_normalizers():
    for field in (
        "places.businessStatus",
        "places.types",
        "places.primaryTypeDisplayName",
        "places.reviews",
    ):
        assert field in ESSENTIAL_FIELD_MASK
    for field in ("businessStatus", "types", "primaryTypeDisplayName", "reviews"):
        assert field in DETAILS_FIELD_MASK
    # Details tidak boleh memakai prefix "places.".
    assert not DETAILS_FIELD_MASK.startswith("places.")


def test_district_tool_falls_back_from_kelurahan_to_kecamatan():
    """Nominatim memberi village (kelurahan) + municipality (kecamatan)."""
    import httpx
    from app.services.quota_service import QuotaService

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "address": {
                    "village": "Ketabang",
                    "municipality": "Genteng",
                    "city": "Surabaya",
                    "state": "Jawa Timur",
                }
            },
        )

    tool = DistrictTool(
        base_url="https://nominatim.test",
        user_agent="test-agent/1.0",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        mapping_path="data/district_code_mapping.json",
        min_interval_sec=0.0,
        quota_service=QuotaService(),
    )
    result = asyncio.run(tool.resolve(latitude=-7.2575, longitude=112.7521))
    assert result["district_name"] == "Ketabang"
    assert result["matched_district_name"] == "Genteng"
    assert result["district_code"] == "357807"
    assert result["mapping_source"].startswith("local_reference:")


def test_generated_district_mapping_is_loadable_and_never_guesses():
    tool = DistrictTool(mapping_path="data/district_code_mapping.json", min_interval_sec=0)
    assert tool.has_mapping_table is True
    code, source = tool._lookup_code("Karang Pilang", "Kota Surabaya")
    assert code == "357801"
    assert source.startswith("local_reference:")
    # Kecamatan yang tidak ada di tabel tidak boleh dikarang.
    missing_code, missing_source = tool._lookup_code("Kecamatan Fiktif", "Kota Fiktif")
    assert missing_code is None
    assert missing_source == "unmapped"
