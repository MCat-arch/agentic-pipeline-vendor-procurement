"""Test Tahap 04: shipping validation order, cache/idempotency, adapter."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from typing import Any

import httpx
import pytest

from app.database.repositories import ShippingRepository
from app.schemas.shipping import ShippingResponseSchema
from app.services.quota_service import QuotaService
from app.services.shipping_service import ShippingService, build_idempotency_key
from app.tools.shipping_adapter import (
    ApiCoIdShippingAdapter,
    ShippingProviderError,
    normalize_shipping_response,
)

FIXED_NOW = datetime(2026, 12, 17, 5, 0, 0, tzinfo=timezone.utc)
FIXED_DATE = date(2026, 12, 17)


def base_request(**shipping_overrides: Any) -> dict[str, Any]:
    shipping: dict[str, Any] = {
        "enabled": True,
        "total_weight_gram": 1500.0,
        "item_value_idr": 100000.0,
    }
    shipping.update(shipping_overrides)
    return {
        "product": {"category": "handuk", "keyword": "handuk", "quantity": 2},
        "user_location": {
            "latitude": -7.2575,
            "longitude": 112.7521,
            "district_code": "DEST-01",
        },
        "shipping": shipping,
    }


def base_vendor(**overrides: Any) -> dict[str, Any]:
    base = {
        "vendor_id": "V1",
        "vendor": {
            "id": "V1",
            "location": {
                "latitude": -7.26,
                "longitude": 112.75,
                "district_code": "ORIGIN-01",
            },
        },
    }
    base.update(overrides)
    return base


def sample_rate(**overrides: Any) -> dict[str, Any]:
    rate: dict[str, Any] = {
        "courier_code": "JNE",
        "courier_name": "JNE",
        "service_code": "REG",
        "service_name": "Reguler",
        "etd": "2-3 hari",
        "price": 12000.0,
        "handling_fee": 1000.0,
        "total_price": 13000.0,
    }
    rate.update(overrides)
    return rate


class FakeAdapter:
    def __init__(
        self,
        *,
        configured: bool = True,
        rates: list[dict[str, Any]] | None = None,
        quote_id: str = "QUOTE-1",
        fail: Exception | None = None,
    ) -> None:
        self.configured = configured
        self.rates = rates if rates is not None else [sample_rate()]
        self.quote_id = quote_id
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def get_rates(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(payload))
        if self.fail is not None:
            raise self.fail
        return {
            "quote_id": self.quote_id,
            "rates": [dict(rate) for rate in self.rates],
        }


def make_service(
    *,
    adapter: FakeAdapter | None = None,
    repo: ShippingRepository | None = None,
    provider_name: str = "api_co_id",
    today: date = FIXED_DATE,
    district_tool: Any = None,
) -> ShippingService:
    return ShippingService(
        shipping_repository=repo,
        adapter=adapter,
        provider_name=provider_name,
        district_tool=district_tool,
        now_fn=lambda: FIXED_NOW,
        today_fn=lambda: today,
    )


# ---------------------------------------------------------------------------
# Urutan validasi deterministik
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shipping_disabled_returns_not_requested_even_without_provider():
    service = make_service(adapter=None)
    result = await service.shipping_enrichment(
        vendor=base_vendor(), request=base_request(enabled=False)
    )
    assert result["status"] == "not_requested"
    assert result["reason"] == "SHIPPING_NOT_REQUESTED"
    assert result["rates"] == []


@pytest.mark.asyncio
async def test_shipping_provider_not_configured_checked_before_inputs():
    for adapter in (None, FakeAdapter(configured=False)):
        service = make_service(adapter=adapter)
        request = base_request()
        request["user_location"] = {"latitude": -7.2, "longitude": 112.7}
        request["shipping"] = {"enabled": True}
        result = await service.shipping_enrichment(
            vendor={"vendor_id": "V1", "vendor": {"location": {}}}, request=request
        )
        assert result["status"] == "skipped"
        assert result["reason"] == "PROVIDER_NOT_CONFIGURED"

    service = make_service(adapter=FakeAdapter(), provider_name="none")
    result = await service.shipping_enrichment(
        vendor=base_vendor(), request=base_request()
    )
    assert result["reason"] == "PROVIDER_NOT_CONFIGURED"


@pytest.mark.asyncio
async def test_shipping_missing_district_code_checked_before_weight():
    adapter = FakeAdapter()
    service = make_service(adapter=adapter)
    vendor = base_vendor()
    vendor["vendor"]["location"].pop("district_code")
    request = base_request()
    request["user_location"].pop("district_code")
    request["shipping"] = {"enabled": True}
    result = await service.shipping_enrichment(vendor=vendor, request=request)
    assert result["status"] == "skipped"
    assert result["reason"] == "DISTRICT_CODE_NOT_AVAILABLE"
    assert adapter.calls == []


@pytest.mark.asyncio
async def test_shipping_missing_weight_and_item_value_reasons():
    adapter = FakeAdapter()
    service = make_service(adapter=adapter)
    request = base_request()
    request["shipping"] = {"enabled": True}
    result = await service.shipping_enrichment(vendor=base_vendor(), request=request)
    assert result["status"] == "skipped"
    assert result["reason"] == "WEIGHT_NOT_AVAILABLE"

    request = base_request()
    request["shipping"] = {"enabled": True, "total_weight_gram": 1500.0}
    result = await service.shipping_enrichment(vendor=base_vendor(), request=request)
    assert result["status"] == "skipped"
    assert result["reason"] == "ITEM_VALUE_NOT_AVAILABLE"

    # Harga produk yang not_matched tidak boleh dipakai sebagai item value.
    result = await service.shipping_enrichment(
        vendor=base_vendor(),
        request=request,
        product={
            "match_status": "not_matched",
            "unit_price": 10000.0,
            "weight_per_unit_gram": 500.0,
        },
    )
    assert result["reason"] == "ITEM_VALUE_NOT_AVAILABLE"
    assert adapter.calls == []


# ---------------------------------------------------------------------------
# Prioritas berat, nilai barang, normalisasi & cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shipping_weight_and_item_value_priorities_and_kg_rounding():
    adapter = FakeAdapter()
    service = make_service(adapter=adapter)
    result = await service.shipping_enrichment(
        vendor=base_vendor(), request=base_request()
    )
    assert result["status"] == "available"
    payload = adapter.calls[0]
    assert payload["origin_district_code"] == "ORIGIN-01"
    assert payload["destination_district_code"] == "DEST-01"
    assert payload["weight_kg"] == 2.0  # max(1, ceil(1500 / 1000))
    assert payload["item_value"] == 100000.0
    assert payload["insurance"] is False

    # Prioritas 2: weight_per_unit_gram * quantity; harga dari produk matched.
    adapter2 = FakeAdapter(rates=[sample_rate(price=5000.0, handling_fee=0.0, total_price=5000.0)])
    service2 = make_service(adapter=adapter2)
    request = base_request(enabled=True)
    request["product"] = {"category": "handuk", "keyword": "handuk", "quantity": 3}
    request["shipping"] = {"enabled": True, "weight_per_unit_gram": 400.0}
    result2 = await service2.shipping_enrichment(
        vendor=base_vendor(),
        request=request,
        product={
            "match_status": "partially_matched",
            "unit_price": 2500.0,
            "weight_per_unit_gram": 9999.0,
        },
    )
    assert result2["status"] == "available"
    payload2 = adapter2.calls[0]
    assert payload2["weight_kg"] == 2.0  # ceil(400*3/1000)=2
    assert payload2["item_value"] == 7500.0  # 2500*3

    # Prioritas 3: berat dari product_enrichment bila input eksplisit kosong.
    adapter3 = FakeAdapter()
    service3 = make_service(adapter=adapter3)
    request3 = base_request(enabled=True, item_value_idr=10000.0)
    request3["shipping"] = {"enabled": True, "item_value_idr": 10000.0}
    request3["product"] = {"category": "handuk", "keyword": "handuk", "quantity": 2}
    result3 = await service3.shipping_enrichment(
        vendor=base_vendor(),
        request=request3,
        product={
            "match_status": "matched",
            "unit_price": None,
            "weight_per_unit_gram": 450.0,
        },
    )
    assert result3["status"] == "available"
    assert adapter3.calls[0]["weight_kg"] == 1.0  # max(1, ceil(900/1000))


@pytest.mark.asyncio
async def test_shipping_cache_idempotency_prevents_duplicate_api_calls(mock_db):
    repo = ShippingRepository(mock_db)
    adapter = FakeAdapter()
    service = make_service(adapter=adapter, repo=repo)
    request = base_request()

    first = await service.shipping_enrichment(vendor=base_vendor(), request=request)
    second = await service.shipping_enrichment(vendor=base_vendor(), request=request)

    assert first["status"] == "available"
    assert second["status"] == "available"
    assert first["quote_id"] == second["quote_id"] == "QUOTE-1"
    assert len(adapter.calls) == 1  # request duplikat tidak menagih API lagi

    expected_key = build_idempotency_key(
        "ORIGIN-01", "DEST-01", 2.0, 100000.0, "2026-12-17"
    )
    assert expected_key == hashlib.sha256(
        b"ORIGIN-01|DEST-01|2|100000|2026-12-17"
    ).hexdigest()
    stored = await repo.get_by_idempotency_key(expected_key)
    assert stored is not None
    assert stored["quote_id"] == "QUOTE-1"
    assert stored["origin_district_code"] == "ORIGIN-01"
    assert stored["destination_district_code"] == "DEST-01"
    assert stored["weight_kg"] == 2.0
    assert stored["item_value"] == 100000.0
    assert len(stored["rates"]) == 1
    assert len(await repo.list_recent()) == 1

    # Vendor lain dengan rute/berat/nilai/date bucket sama berbagi cache idempotency.
    other_vendor = base_vendor(vendor_id="V2")
    other_vendor["vendor"]["id"] = "V2"
    third = await service.shipping_enrichment(vendor=other_vendor, request=request)
    assert third["status"] == "available"
    assert len(adapter.calls) == 1

    # Date bucket berbeda menghasilkan key baru dan memanggil API lagi.
    next_day_service = make_service(
        adapter=adapter, repo=repo, today=date(2026, 12, 18)
    )
    fourth = await next_day_service.shipping_enrichment(
        vendor=base_vendor(), request=request
    )
    assert fourth["status"] == "available"
    assert len(adapter.calls) == 2


@pytest.mark.asyncio
async def test_shipping_provider_failure_returns_failed_without_raising():
    adapter = FakeAdapter(fail=RuntimeError("provider down"))
    service = make_service(adapter=adapter)
    result = await service.shipping_enrichment(
        vendor=base_vendor(), request=base_request()
    )
    assert result["status"] == "failed"
    assert "provider down" in result["reason"]
    assert result["rates"] == []


@pytest.mark.asyncio
async def test_shipping_empty_rates_returns_unavailable():
    adapter = FakeAdapter(rates=[])
    service = make_service(adapter=adapter)
    result = await service.shipping_enrichment(
        vendor=base_vendor(), request=base_request()
    )
    assert result["status"] == "unavailable"
    assert result["reason"] == "NO_RATES_RETURNED"


@pytest.mark.asyncio
async def test_shipping_resolves_missing_district_codes_via_district_tool():
    class FakeDistrict:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def resolve(self, *, latitude, longitude, cache_key=None, request_id=None):
            self.calls.append(str(cache_key))
            if str(cache_key).startswith("user:"):
                return {"district_code": "DEST-RESOLVED", "mapping_source": "local"}
            return {"district_code": "ORIGIN-RESOLVED", "mapping_source": "local"}

    district = FakeDistrict()
    adapter = FakeAdapter()
    service = make_service(adapter=adapter, district_tool=district)
    request = base_request()
    request["user_location"].pop("district_code")
    vendor = base_vendor()
    vendor["vendor"]["location"].pop("district_code")
    result = await service.shipping_enrichment(vendor=vendor, request=request)
    assert result["status"] == "available"
    assert adapter.calls[0]["origin_district_code"] == "ORIGIN-RESOLVED"
    assert adapter.calls[0]["destination_district_code"] == "DEST-RESOLVED"
    assert any(key.startswith("user:") for key in district.calls)


# ---------------------------------------------------------------------------
# Adapter api.co.id & normalisasi
# ---------------------------------------------------------------------------


def test_normalize_shipping_response_handles_aliases_and_flags():
    normalized = normalize_shipping_response(
        {
            "data": {
                "quote_id": "Q-99",
                "rates": [
                    {
                        "courier": "JNE",
                        "service": "REG",
                        "cost": 15000,
                        "etd": "3-4 hari",
                    },
                    {
                        "courier_code": "POS",
                        "courier_name": "POS Indonesia",
                        "service_code": "Kilat",
                        "service_name": "Kilat Khusus",
                        "price": 9000,
                        "handling_fee": 1000,
                        "total_price": 10000,
                        "etd": "1-2 hari",
                    },
                ],
            }
        }
    )
    assert normalized["quote_id"] == "Q-99"
    assert len(normalized["rates"]) == 2
    pos = normalized["rates"][1]
    assert pos["courier_code"] == "POS"
    assert pos["service_code"] == "Kilat"
    assert pos["service_name"] == "Kilat Khusus"
    assert pos["total_price"] == 10000.0
    assert pos["is_cheapest"] is True
    assert pos["is_fastest"] is True
    assert normalized["rates"][0]["courier_code"] == "JNE"
    assert normalized["rates"][0]["price"] == 15000.0


def test_normalize_shipping_response_keeps_provider_service_name_verbatim():
    normalized = normalize_shipping_response(
        {
            "data": {
                "quote_id": "Q-HALU",
                "rates": [
                    {
                        "courier_code": "SiCepat",
                        "courier_name": "SiCepat",
                        "service_code": "HALU",
                        "service_name": "Harga Mulai Lima Ribu",
                        "etd": "3-5",
                        "price": 5100,
                        "handling_fee": 0,
                        "total_price": 5100,
                    }
                ],
            }
        }
    )
    rate = normalized["rates"][0]
    assert rate["service_code"] == "HALU"
    assert rate["service_name"] == "Harga Mulai Lima Ribu"
    assert rate["total_price"] == 5100.0


@pytest.mark.asyncio
async def test_adapter_get_rates_uses_get_header_and_normalizes_data():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        assert request.method == "GET"
        assert request.url.path == "/courier/v2/rates"
        assert request.url.host == "use.api.example"
        assert request.headers["x-api-co-id"] == "secret-key"
        # api.co.id membaca parameter dari query string, bukan body GET.
        body = dict(request.url.params)
        assert body == {
            "origin_district_code": "ORIGIN-01",
            "destination_district_code": "DEST-01",
            "weight": "2.0",
            "item_value": "100000.0",
            "insurance": "true",
        }
        assert request.content == b""
        return httpx.Response(
            200,
            json={
                "data": {
                    "quote_id": "Q-1",
                    "rates": [
                        {
                            "courier_code": "JNE",
                            "courier_name": "JNE",
                            "service_code": "REG",
                            "service_name": "Reguler",
                            "etd": "2-3",
                            "price": 12000,
                            "handling_fee": 0,
                            "total_price": 12000,
                        }
                    ],
                }
            },
        )

    quota = QuotaService()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = ApiCoIdShippingAdapter(
        api_key="secret-key",
        base_url="https://use.api.example",
        client=client,
        quota_service=quota,
        retry_backoff_sec=0,
    )
    assert adapter.configured is True
    result = await adapter.get_rates(
        {
            "origin_district_code": "ORIGIN-01",
            "destination_district_code": "DEST-01",
            "weight_kg": 2.0,
            "item_value": 100000.0,
            "insurance": True,
        },
        vendor_id="V1",
        request_id="R1",
    )
    assert result["quote_id"] == "Q-1"
    assert result["rates"][0]["service_code"] == "REG"
    assert result["rates"][0]["service_name"] == "Reguler"
    assert result["rates"][0]["total_price"] == 12000.0
    assert quota.events()[-1]["status"] == "success"
    assert quota.events()[-1]["request_id"] == "R1"
    await client.aclose()


@pytest.mark.asyncio
async def test_adapter_retries_once_on_transient_and_fails_fast_on_4xx():
    calls = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"data": {"quote_id": "Q", "rates": []}})

    quota = QuotaService()
    client = httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler))
    adapter = ApiCoIdShippingAdapter(
        api_key="k", client=client, quota_service=quota, retry_backoff_sec=0
    )
    result = await adapter.get_rates(
        {
            "origin_district_code": "A",
            "destination_district_code": "B",
            "weight_kg": 1,
            "item_value": 1000,
        }
    )
    assert result == {"quote_id": "Q", "rates": []}
    assert calls == 2
    assert [e["status"] for e in quota.events()] == ["retry", "success"]
    await client.aclose()

    calls_4xx = 0

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls_4xx
        calls_4xx += 1
        return httpx.Response(400, json={"error": "bad input"})

    quota2 = QuotaService()
    client2 = httpx.AsyncClient(transport=httpx.MockTransport(bad_request_handler))
    adapter2 = ApiCoIdShippingAdapter(
        api_key="k", client=client2, quota_service=quota2, retry_backoff_sec=0
    )
    with pytest.raises(ShippingProviderError):
        await adapter2.get_rates(
            {
                "origin_district_code": "A",
                "destination_district_code": "B",
                "weight_kg": 1,
                "item_value": 1000,
            }
        )
    assert calls_4xx == 1
    assert quota2.events()[-1]["status"] == "failed"
    await client2.aclose()


@pytest.mark.asyncio
async def test_real_adapter_without_key_is_skipped_by_service():
    adapter = ApiCoIdShippingAdapter(api_key="")
    assert adapter.configured is False
    service = make_service(adapter=adapter)
    result = await service.shipping_enrichment(
        vendor=base_vendor(), request=base_request()
    )
    assert result["status"] == "skipped"
    assert result["reason"] == "PROVIDER_NOT_CONFIGURED"
    # Response selalu lolos kontrak schema final.
    ShippingResponseSchema.model_validate(result)
