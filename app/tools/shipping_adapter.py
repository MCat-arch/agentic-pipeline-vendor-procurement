"""Adapter api.co.id Courier v2 (tidak pernah diekspos ke LLM, docs/04 §3)."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import httpx

from app.services.quota_service import QuotaService, get_quota_service

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


class ShippingProviderError(RuntimeError):
    """Kegagalan provider shipping; pesan tidak memuat API key."""


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(raw: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = raw.get(key)
        if value not in (None, ""):
            return value
    return None


def _parse_etd_days(etd: Optional[str]) -> Optional[float]:
    if not etd:
        return None
    text = str(etd).lower().replace(",", ".")
    current = ""
    for char in text:
        if char.isdigit() or char == ".":
            current += char
        elif current:
            break
    try:
        return float(current)
    except ValueError:
        return None


def normalize_shipping_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalisasi ``data.rates`` dan ``data.quote_id`` menjadi bentuk internal."""
    if not isinstance(payload, dict):
        raise ShippingProviderError("Respons provider shipping bukan objek JSON")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ShippingProviderError("Respons provider shipping tidak memiliki objek data")
    raw_rates = data.get("rates")
    if raw_rates is None:
        raw_rates = []
    if not isinstance(raw_rates, list):
        raise ShippingProviderError("Field data.rates harus berupa list")

    rates: list[dict[str, Any]] = []
    for raw in raw_rates:
        if not isinstance(raw, dict):
            continue
        price = _as_float(_first(raw, "price", "cost", "shipping_cost", "rate"))
        handling_fee = _as_float(
            _first(raw, "handling_fee", "admin_fee", "fee")
        ) or 0.0
        total_price = _as_float(
            _first(raw, "total_price", "total", "grand_total")
        )
        if total_price is None and price is not None:
            total_price = price + handling_fee
        if price is None and total_price is not None:
            price = max(0.0, total_price - handling_fee)
        if price is None or total_price is None:
            continue

        courier_code = str(
            _first(raw, "courier_code", "courier", "code", "courier_id") or ""
        ).strip()
        courier_name = str(
            _first(raw, "courier_name", "courier", "name") or courier_code
        ).strip()
        service_code = str(
            _first(raw, "service_code", "service", "service_type", "type") or ""
        ).strip()
        service_name = str(
            _first(raw, "service_name", "service", "description") or service_code
        ).strip()
        if not courier_code or not service_code:
            continue
        etd_value = _first(
            raw, "etd", "estimated_delivery", "duration", "lead_time", "estimation"
        )
        etd = None if etd_value is None else str(etd_value)
        rates.append(
            {
                "courier_code": courier_code,
                "courier_name": courier_name,
                "service_code": service_code,
                "service_name": service_name,
                "etd": etd,
                "price": max(0.0, float(price)),
                "handling_fee": max(0.0, float(handling_fee)),
                "total_price": max(0.0, float(total_price)),
                "is_cheapest": False,
                "is_fastest": False,
            }
        )

    if rates:
        cheapest_index = min(
            range(len(rates)), key=lambda idx: rates[idx]["total_price"]
        )
        rates[cheapest_index]["is_cheapest"] = True
        with_etd = [
            (idx, _parse_etd_days(rate.get("etd")))
            for idx, rate in enumerate(rates)
            if _parse_etd_days(rate.get("etd")) is not None
        ]
        if with_etd:
            fastest_index = min(with_etd, key=lambda item: item[1])[0]
            rates[fastest_index]["is_fastest"] = True

    quote_id = _first(data, "quote_id", "id", "quoteId") or _first(
        payload, "quote_id", "quoteId"
    )
    return {
        "quote_id": None if quote_id is None else str(quote_id),
        "rates": rates,
    }


class ApiCoIdShippingAdapter:
    """Klien GET ``/courier/v2/rates`` dengan header ``x-api-co-id``."""

    provider_name = "api_co_id"

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://use.api.co.id",
        timeout_sec: float = 8.0,
        max_retries: int = 1,
        retry_backoff_sec: float = 0.2,
        client: Optional[httpx.AsyncClient] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        quota_service: Optional[QuotaService] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self._client = client
        self._transport = transport
        self.quota = quota_service or get_quota_service()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _make_client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(self.timeout_sec)
        if self._client is not None:
            return self._client
        return httpx.AsyncClient(timeout=timeout, transport=self._transport)

    async def get_rates(
        self,
        payload: dict[str, Any],
        *,
        request_id: Optional[str] = None,
        vendor_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Panggil provider maksimal 1 retry untuk kegagalan jaringan sementara."""
        if not self.configured:
            raise ShippingProviderError("SHIPPING_PROVIDER_NOT_CONFIGURED")
        vendor_id = vendor_id or payload.get("vendor_id")
        request_id = request_id or payload.get("request_id")
        body = {
            "origin_district_code": payload.get("origin_district_code"),
            "destination_district_code": payload.get("destination_district_code"),
            "weight": payload.get("weight_kg", payload.get("weight")),
            "item_value": payload.get("item_value"),
            "insurance": bool(payload.get("insurance", False)),
        }
        url = f"{self.base_url}/courier/v2/rates"
        headers = {
            "x-api-co-id": self.api_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        owns_client = self._client is None

        async def attempt() -> httpx.Response:
            client = self._make_client()
            try:
                # api.co.id Courier v2 membaca parameter dari query string;
                # body JSON pada GET diabaikan gateway (dibalas HTTP 400).
                return await client.request(
                    "GET", url, headers=headers, params=body, timeout=self.timeout_sec
                )
            finally:
                if owns_client:
                    await client.aclose()

        last_error: Optional[Exception] = None
        for index in range(self.max_retries + 1):
            has_more = index < self.max_retries
            try:
                response = await attempt()
            except httpx.TimeoutException as exc:
                last_error = exc
                if has_more:
                    self.quota.record(
                        provider="shipping",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": "timeout"},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="shipping",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="timeout",
                )
                raise ShippingProviderError("SHIPPING_REQUEST_TIMEOUT") from exc
            except httpx.HTTPError as exc:
                last_error = exc
                if has_more:
                    self.quota.record(
                        provider="shipping",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": type(exc).__name__},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="shipping",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": type(exc).__name__},
                )
                raise ShippingProviderError("SHIPPING_NETWORK_ERROR") from exc

            if response.status_code in TRANSIENT_STATUS_CODES and has_more:
                self.quota.record(
                    provider="shipping",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="retry",
                    metadata={"http_status": response.status_code},
                )
                if self.retry_backoff_sec > 0:
                    await asyncio.sleep(self.retry_backoff_sec)
                continue

            if response.status_code >= 400:
                self.quota.record(
                    provider="shipping",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"http_status": response.status_code},
                )
                raise ShippingProviderError(
                    f"SHIPPING_HTTP_{response.status_code}"
                )

            try:
                data = response.json()
                normalized = normalize_shipping_response(data)
            except ShippingProviderError:
                self.quota.record(
                    provider="shipping",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "invalid_response"},
                )
                raise
            except ValueError as exc:
                self.quota.record(
                    provider="shipping",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "invalid_json"},
                )
                raise ShippingProviderError("SHIPPING_INVALID_RESPONSE") from exc

            self.quota.record(
                provider="shipping",
                vendor_id=vendor_id,
                request_id=request_id,
                status="success",
            )
            return normalized

        # Loop selalu return/raise; blok ini hanya untuk kelengkapan tipe.
        raise ShippingProviderError("SHIPPING_NETWORK_ERROR") from last_error
