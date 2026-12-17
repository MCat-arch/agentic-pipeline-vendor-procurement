"""Shipping service deterministik (docs/04 §4.1).

Urutan validasi tidak boleh diubah: enabled → provider → district code →
berat → nilai barang → idempotency/cache → maksimal 1 request per vendor.
"""

from __future__ import annotations

import hashlib
import math
from datetime import date, datetime, timezone
from typing import Any, Callable, Optional

from app.schemas.enums import ShippingStatus
from app.schemas.shipping import (
    ShippingRateOption,
    ShippingRequestSchema,
    ShippingResponseSchema,
)


def build_idempotency_key(
    origin_district_code: str,
    destination_district_code: str,
    weight_kg: float,
    item_value: float,
    date_bucket: str,
) -> str:
    """SHA-256 dari (origin, destination, weight_kg, item_value, date_bucket)."""
    canonical = "|".join(
        [
            str(origin_district_code).strip(),
            str(destination_district_code).strip(),
            f"{float(weight_kg):g}",
            f"{float(item_value):g}",
            str(date_bucket),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {}


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class ShippingService:
    """Orkestrasi validasi deterministik, idempotency cache, dan adapter."""

    def __init__(
        self,
        *,
        shipping_repository: Optional[Any] = None,
        adapter: Optional[Any] = None,
        provider_name: str = "api_co_id",
        district_tool: Optional[Any] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        today_fn: Optional[Callable[[], date]] = None,
    ) -> None:
        self.shipping_repository = shipping_repository
        self.adapter = adapter
        self.provider_name = (provider_name or "").strip()
        self.district_tool = district_tool
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._today_fn = today_fn or (lambda: datetime.now(timezone.utc).date())

    def _now(self) -> datetime:
        value = self._now_fn()
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _provider_configured(self) -> bool:
        if not self.provider_name or self.provider_name.lower() == "none":
            return False
        if self.adapter is None:
            return False
        return bool(getattr(self.adapter, "configured", True))

    @staticmethod
    def _response(
        status: ShippingStatus,
        *,
        provider: Optional[str],
        reason: Optional[str] = None,
        quote_id: Optional[str] = None,
        rates: Optional[list[Any]] = None,
        quoted_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        return ShippingResponseSchema(
            status=status,
            quote_id=quote_id,
            reason=reason,
            rates=rates or [],
            provider=provider,
            quoted_at=quoted_at,
        ).model_dump(mode="json")

    def _from_cached(self, doc: dict[str, Any]) -> dict[str, Any]:
        try:
            return ShippingResponseSchema.model_validate(
                {
                    "status": doc.get("status") or ShippingStatus.AVAILABLE.value,
                    "quote_id": doc.get("quote_id"),
                    "reason": doc.get("reason"),
                    "rates": doc.get("rates") or [],
                    "provider": doc.get("provider") or self.provider_name,
                    "quoted_at": doc.get("quoted_at"),
                }
            ).model_dump(mode="json")
        except Exception:  # noqa: BLE001 - cache korup diabaikan, lanjut ke API
            return {}

    async def _resolve_district(
        self,
        *,
        latitude: Any,
        longitude: Any,
        cache_key: str,
        request_id: Optional[str],
    ) -> Optional[str]:
        if self.district_tool is None:
            return None
        lat = _to_float(latitude)
        lon = _to_float(longitude)
        if lat is None or lon is None:
            return None
        try:
            resolved = await self.district_tool.resolve(
                latitude=lat,
                longitude=lon,
                cache_key=cache_key,
                request_id=request_id,
            )
        except Exception:  # noqa: BLE001 - kegagalan geocoding = kode tidak tersedia
            return None
        code = (resolved or {}).get("district_code")
        return str(code).strip() if code not in (None, "") else None

    async def get_quote(
        self,
        *,
        vendor: Optional[dict[str, Any]],
        request: dict[str, Any],
        business: Optional[dict[str, Any]] = None,
        product: Optional[dict[str, Any]] = None,
        destination_district_code: Optional[str] = None,
        origin_district_code: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        request_dict = _as_dict(request)
        request_id = request_id or request_dict.get("_request_id")
        vendor_row = _as_dict(vendor)
        vendor_data = (
            vendor_row.get("vendor")
            if isinstance(vendor_row.get("vendor"), dict)
            else vendor_row
        )
        vendor_data = vendor_data or {}
        vendor_id = (
            vendor_row.get("vendor_id")
            or vendor_row.get("id")
            or vendor_data.get("id")
        )
        vendor_id = None if vendor_id is None else str(vendor_id)
        business_dict = _as_dict(business)
        product_dict = _as_dict(product)

        # 1. Shipping tidak diminta.
        shipping_pref = _as_dict(request_dict.get("shipping"))
        enabled = bool(shipping_pref.get("enabled", True))
        if not enabled:
            return self._response(
                ShippingStatus.NOT_REQUESTED,
                provider=self.provider_name or None,
                reason="SHIPPING_NOT_REQUESTED",
            )

        # 2. Provider belum dikonfigurasi/aktif.
        if not self._provider_configured():
            return self._response(
                ShippingStatus.SKIPPED,
                provider=self.provider_name or None,
                reason="PROVIDER_NOT_CONFIGURED",
            )

        # 3. District code asal & tujuan (dari Stage A atau dokumen vendor/user).
        vendor_location = _as_dict(vendor_data.get("location"))
        origin = (
            origin_district_code
            or business_dict.get("district_code")
            or vendor_location.get("district_code")
            or vendor_data.get("district_code")
        )
        if origin in (None, ""):
            origin = await self._resolve_district(
                latitude=vendor_location.get("latitude"),
                longitude=vendor_location.get("longitude"),
                cache_key=f"{vendor_id}:origin" if vendor_id else "origin",
                request_id=request_id,
            )
        origin = str(origin).strip() if origin not in (None, "") else ""

        user_location = _as_dict(request_dict.get("user_location"))
        destination = (
            destination_district_code
            or user_location.get("district_code")
            or request_dict.get("destination_district_code")
        )
        if destination in (None, ""):
            destination = await self._resolve_district(
                latitude=user_location.get("latitude"),
                longitude=user_location.get("longitude"),
                cache_key=(
                    f"user:{float(user_location['latitude']):.5f},"
                    f"{float(user_location['longitude']):.5f}"
                    if user_location.get("latitude") is not None
                    and user_location.get("longitude") is not None
                    else "user"
                ),
                request_id=request_id,
            )
        destination = str(destination).strip() if destination not in (None, "") else ""

        if not origin or not destination:
            return self._response(
                ShippingStatus.SKIPPED,
                provider=self.provider_name,
                reason="DISTRICT_CODE_NOT_AVAILABLE",
            )

        product_query = _as_dict(request_dict.get("product"))
        quantity_raw = product_query.get("quantity", 1)
        quantity = int(quantity_raw) if quantity_raw is not None else 1
        if quantity <= 0:
            quantity = 1

        # 4. Berat total (gram) → kg dibulatkan ke atas, minimal 1 kg.
        total_weight_gram = _to_float(shipping_pref.get("total_weight_gram"))
        if total_weight_gram is None:
            per_unit = _to_float(shipping_pref.get("weight_per_unit_gram"))
            if per_unit is not None:
                total_weight_gram = per_unit * quantity
        if total_weight_gram is None:
            product_weight = _to_float(product_dict.get("weight_per_unit_gram"))
            if product_weight is not None:
                total_weight_gram = product_weight * quantity
        if total_weight_gram is None or total_weight_gram <= 0:
            return self._response(
                ShippingStatus.SKIPPED,
                provider=self.provider_name,
                reason="WEIGHT_NOT_AVAILABLE",
            )
        weight_kg = float(max(1, math.ceil(total_weight_gram / 1000.0)))

        # 5. Nilai barang (IDR).
        item_value = _to_float(shipping_pref.get("item_value_idr"))
        if item_value is None:
            product_price = _to_float(product_dict.get("unit_price"))
            match_status = product_dict.get("match_status")
            if product_price is not None and match_status not in {
                "not_matched",
                "not_found",
            }:
                item_value = product_price * quantity
        if item_value is None or item_value < 0:
            return self._response(
                ShippingStatus.SKIPPED,
                provider=self.provider_name,
                reason="ITEM_VALUE_NOT_AVAILABLE",
            )

        # 6. Idempotency key + cache shipping_quotes.
        date_bucket = self._today_fn().isoformat()
        idempotency_key = build_idempotency_key(
            origin, destination, weight_kg, item_value, date_bucket
        )
        insurance = bool(shipping_pref.get("insurance", False))
        shipping_request = ShippingRequestSchema(
            vendor_id=vendor_id or "unknown",
            origin_district_code=origin,
            destination_district_code=destination,
            weight_kg=weight_kg,
            item_value=float(item_value),
            insurance=insurance,
            idempotency_key=idempotency_key,
        )

        if self.shipping_repository is not None:
            try:
                cached = await self.shipping_repository.get_by_idempotency_key(
                    idempotency_key
                )
            except Exception:  # noqa: BLE001 - cache rusak tidak menghalangi API
                cached = None
            if isinstance(cached, dict):
                cached_response = self._from_cached(cached)
                if cached_response:
                    return cached_response

        # 7. Maksimal 1 request per vendor per idempotency key.
        payload = shipping_request.model_dump()
        # Teruskan request_id bila ada (tanpa menimpa dengan None).
        if request_id:
            payload["request_id"] = request_id
        try:
            normalized = await self.adapter.get_rates(payload)
        except Exception as exc:  # noqa: BLE001 - kegagalan provider tidak fatal
            reason = str(exc).strip() or type(exc).__name__
            return self._response(
                ShippingStatus.FAILED,
                provider=self.provider_name,
                reason=reason[:200],
            )

        normalized_dict = _as_dict(normalized)
        raw_rates = normalized_dict.get("rates")
        if not isinstance(raw_rates, list):
            return self._response(
                ShippingStatus.FAILED,
                provider=self.provider_name,
                reason="INVALID_PROVIDER_RESPONSE",
            )
        try:
            rates = [
                ShippingRateOption.model_validate(item)
                if not isinstance(item, ShippingRateOption)
                else item
                for item in raw_rates
            ]
        except Exception:  # noqa: BLE001 - normalisasi rate tidak valid
            return self._response(
                ShippingStatus.FAILED,
                provider=self.provider_name,
                reason="INVALID_PROVIDER_RATES",
            )
        if not rates:
            return self._response(
                ShippingStatus.UNAVAILABLE,
                provider=self.provider_name,
                reason="NO_RATES_RETURNED",
            )

        quoted_at = self._now()
        quote_id = normalized_dict.get("quote_id")
        quote_doc = {
            "idempotency_key": idempotency_key,
            "vendor_id": vendor_id,
            "request_id": request_id,
            "origin_district_code": origin,
            "destination_district_code": destination,
            "weight_kg": weight_kg,
            "item_value": float(item_value),
            "insurance": insurance,
            "date_bucket": date_bucket,
            "provider": self.provider_name,
            "status": ShippingStatus.AVAILABLE.value,
            "quote_id": None if quote_id is None else str(quote_id),
            "rates": [item.model_dump(mode="json") for item in rates],
            "quoted_at": quoted_at,
        }
        if self.shipping_repository is not None:
            try:
                saved = await self.shipping_repository.save_quote(quote_doc)
                if isinstance(saved, dict) and saved.get("idempotency_key"):
                    quote_doc = saved
            except Exception:  # noqa: BLE001 - quote tetap dikembalikan ke user
                pass
        return self._response(
            ShippingStatus.AVAILABLE,
            provider=self.provider_name,
            quote_id=quote_doc.get("quote_id"),
            rates=quote_doc.get("rates") or rates,
            quoted_at=quote_doc.get("quoted_at") or quoted_at,
        )

    async def shipping_enrichment(
        self,
        *,
        vendor: Optional[dict[str, Any]] = None,
        request: dict[str, Any],
        business: Optional[dict[str, Any]] = None,
        product: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Provider adapter untuk ``enrich_stage_b_shipping``."""
        return await self.get_quote(
            vendor=vendor,
            request=request,
            business=business,
            product=product,
        )
