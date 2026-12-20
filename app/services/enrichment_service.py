"""Orkestrasi Business & Product enrichment dengan cache & provenance."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from app.schemas.enums import ProductMatchStatus
from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.product import ProductExtractionSchema, ProvenanceRecord
from app.services.quota_service import QuotaService, get_quota_service

REQUIRED_PRODUCT_FIELDS = ["unit_price", "weight_per_unit_gram"]


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {}


def _parse_opening_hours(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [line.strip() for line in value.splitlines() if line.strip()]
    return []


def _product_request_digest(request: dict[str, Any]) -> str:
    product = _as_dict(request.get("product"))
    payload = {
        "category": product.get("category"),
        "keyword": product.get("keyword"),
        "specifications": product.get("specifications") or {},
        "unit": product.get("unit"),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


class EnrichmentService:
    """Implementasi provider enrichment nyata untuk node Stage A."""

    def __init__(
        self,
        *,
        settings: Optional[Any] = None,
        enrichment_repository: Optional[Any] = None,
        vendor_repository: Optional[Any] = None,
        places_client: Optional[Any] = None,
        website_tool: Optional[Any] = None,
        product_extractor: Optional[Any] = None,
        district_tool: Optional[Any] = None,
        quota_service: Optional[QuotaService] = None,
        now_fn: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.repository = enrichment_repository
        self.vendor_repository = vendor_repository
        self.places_client = places_client
        self.website_tool = website_tool
        self.product_extractor = product_extractor
        self.district_tool = district_tool
        self.quota = quota_service or get_quota_service()
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def _now(self) -> datetime:
        value = self._now_fn()
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _business_cache_ttl_hours(self) -> int:
        return int(
            getattr(self.settings, "enrichment_business_cache_ttl_hours", 168) or 168
        )

    def _product_cache_ttl_hours(self) -> int:
        return int(
            getattr(self.settings, "enrichment_product_cache_ttl_hours", 24) or 24
        )

    async def business_enrichment(
        self, *, vendor: dict[str, Any], request: dict[str, Any]
    ) -> dict[str, Any]:
        """Data internal MongoDB → fallback Places Details → mapping district."""
        vendor = _as_dict(vendor)
        request = _as_dict(request)
        vendor_id = str(vendor.get("id") or "") or None
        request_id = request.get("_request_id")
        source = str(vendor.get("source") or "")
        raw_reviews = vendor.get("review_user")
        reviews: list[dict[str, Any]] = (
            [dict(item) for item in raw_reviews if isinstance(item, dict)]
            if isinstance(raw_reviews, list)
            else []
        )

        if self.repository is not None and vendor_id:
            try:
                cached = await self.repository.get_result(vendor_id, "business")
            except Exception:  # noqa: BLE001 - cache opsional
                cached = None
            if isinstance(cached, dict) and isinstance(cached.get("payload"), dict):
                cached_payload = cached["payload"]
                # Cache lama untuk vendor Google Places belum punya field
                # reviews; ambil ulang sekali agar ringkasan AI bisa dibuat.
                if source != "google_places" or "reviews" in cached_payload:
                    try:
                        return BusinessEnrichmentSchema.model_validate(
                            cached_payload
                        ).model_dump(mode="json")
                    except Exception:  # noqa: BLE001 - cache korup diabaikan
                        pass

        location = _as_dict(vendor.get("location"))
        formatted_address = location.get("address") or None
        phone = vendor.get("telephone") or None
        website = vendor.get("website") or None
        opening_hours = _parse_opening_hours(vendor.get("jam_buka"))
        business_status = vendor.get("business_status") or None
        district_code = location.get("district_code") or None
        district_name = location.get("district_name") or None

        internal_fields = [
            formatted_address,
            phone,
            website,
            opening_hours,
            business_status,
            district_code,
            district_name,
        ]
        has_internal = any(bool(value) for value in internal_fields)
        sources: list[str] = ["internal_db"] if has_internal else []

        # Lengkapi alamat/kontak/website yang belum lengkap lewat Places Details.
        # Untuk vendor eksternal, ambil juga teks ulasan (maks. 5) bila belum ada.
        incomplete = not (formatted_address and phone and website)
        needs_external_reviews = source == "google_places" and not reviews
        place_id = vendor.get("place_id")
        if (
            (incomplete or needs_external_reviews)
            and place_id
            and self.places_client is not None
            and getattr(self.places_client, "configured", True)
        ):
            try:
                details = await self.places_client.get_place_details(
                    str(place_id), vendor_id=vendor_id, request_id=request_id
                )
            except Exception:  # noqa: BLE001 - Places gagal, pakai data internal
                details = {}
            if isinstance(details, dict) and details:
                details_added = False
                if not formatted_address and details.get("formatted_address"):
                    formatted_address = str(details["formatted_address"]).strip()
                    details_added = True
                if not phone and details.get("phone"):
                    phone = str(details["phone"]).strip()
                    details_added = True
                if not website and details.get("website"):
                    website = str(details["website"]).strip()
                    details_added = True
                if not opening_hours and details.get("opening_hours"):
                    opening_hours = _parse_opening_hours(details.get("opening_hours"))
                    details_added = details_added or bool(opening_hours)
                if not business_status and details.get("business_status"):
                    business_status = str(details["business_status"]).strip()
                    details_added = True
                if not reviews and isinstance(details.get("reviews"), list):
                    parsed_reviews = [
                        dict(item)
                        for item in details["reviews"]
                        if isinstance(item, dict)
                    ]
                    if parsed_reviews:
                        reviews = parsed_reviews
                        details_added = True
                if details_added or not has_internal:
                    sources.append("google_places")

        # Pastikan district_code vendor terpetakan (tanpa mengarang kode).
        if not district_code and self.district_tool is not None:
            latitude = location.get("latitude")
            longitude = location.get("longitude")
            if latitude is not None and longitude is not None:
                try:
                    resolved = await self.district_tool.resolve(
                        latitude=float(latitude),
                        longitude=float(longitude),
                        cache_key=vendor_id or f"vendor:{float(latitude):.5f},{float(longitude):.5f}",
                        request_id=request_id,
                    )
                except Exception:  # noqa: BLE001 - geocoding opsional
                    resolved = {}
                if isinstance(resolved, dict) and resolved:
                    district_code = resolved.get("district_code") or district_code
                    district_name = district_name or resolved.get("district_name")
                    if resolved.get("district_code"):
                        mapping = str(resolved.get("mapping_source") or "nominatim")
                        if mapping not in sources:
                            sources.append(mapping)
                        if self.vendor_repository is not None and vendor_id:
                            try:
                                await self.vendor_repository.update_district(
                                    vendor_id,
                                    district_code=str(resolved["district_code"]),
                                    district_name=resolved.get("district_name"),
                                    mapping_source=mapping,
                                    resolved_at=resolved.get("resolved_at"),
                                )
                            except Exception:  # noqa: BLE001 - persistensi opsional
                                pass

        has_any = any(
            value
            for value in [
                formatted_address,
                phone,
                website,
                opening_hours,
                business_status,
                district_code,
                district_name,
                reviews,
            ]
        )
        if not has_any:
            payload = BusinessEnrichmentSchema(
                status="unavailable",
                error_reason="BUSINESS_DATA_UNAVAILABLE",
                provenance=None,
            ).model_dump(mode="json")
            return payload

        now = self._now()
        provenance = ProvenanceRecord(
            source_type="+".join(sources) if sources else "internal_db",
            source_url=website or None,
            retrieved_at=now,
            confidence=None,
            evidence_snippet=None,
        )
        payload = BusinessEnrichmentSchema(
            status="success",
            formatted_address=formatted_address,
            phone=phone,
            website=website,
            opening_hours=opening_hours,
            business_status=business_status,
            district_code=district_code,
            district_name=district_name,
            reviews=reviews,
            provenance=provenance,
        ).model_dump(mode="json")

        if self.repository is not None and vendor_id:
            try:
                await self.repository.save_result(
                    vendor_id=vendor_id,
                    task_type="business",
                    payload=payload,
                    expires_at=now
                    + timedelta(hours=self._business_cache_ttl_hours()),
                    provenance=provenance.model_dump(mode="json"),
                )
            except Exception:  # noqa: BLE001 - cache opsional
                pass
        return payload

    @staticmethod
    def _product_fallback(
        *,
        source_type: str,
        missing_extra: str,
        now: datetime,
    ) -> dict[str, Any]:
        return ProductExtractionSchema(
            match_status=ProductMatchStatus.NOT_FOUND,
            unit_price=None,
            weight_per_unit_gram=None,
            missing_fields=[*REQUIRED_PRODUCT_FIELDS, missing_extra],
            provenance=ProvenanceRecord(
                source_type=source_type,
                source_url=None,
                retrieved_at=now,
                confidence=0.0,
                evidence_snippet=None,
            ),
        ).model_dump(mode="json")

    async def product_enrichment(
        self, *, vendor: dict[str, Any], request: dict[str, Any]
    ) -> dict[str, Any]:
        """Cari halaman vendor → ekstrak teks → LLM structured extraction."""
        vendor = _as_dict(vendor)
        request = _as_dict(request)
        vendor_id = str(vendor.get("id") or "") or None
        request_id = request.get("_request_id")
        now = self._now()

        extractor_configured = self.product_extractor is not None and bool(
            getattr(self.product_extractor, "configured", True)
        )
        if not extractor_configured:
            return self._product_fallback(
                source_type="llm_not_configured",
                missing_extra="product_enrichment_unavailable",
                now=now,
            )

        product_query = _as_dict(request.get("product"))
        keyword = str(
            product_query.get("keyword") or product_query.get("category") or ""
        ).strip()
        cache_task_type = f"product:{_product_request_digest(request)}"

        if self.repository is not None and vendor_id:
            try:
                cached = await self.repository.get_result(vendor_id, cache_task_type)
            except Exception:  # noqa: BLE001 - cache opsional
                cached = None
            if isinstance(cached, dict) and isinstance(cached.get("payload"), dict):
                try:
                    return ProductExtractionSchema.model_validate(
                        cached["payload"]
                    ).model_dump(mode="json")
                except Exception:  # noqa: BLE001 - cache korup diabaikan
                    pass

        if self.website_tool is None:
            return self._product_fallback(
                source_type="website_tool_not_configured",
                missing_extra="product_enrichment_unavailable",
                now=now,
            )

        try:
            pages = await self.website_tool.fetch_vendor_pages(
                vendor=vendor,
                keyword=keyword,
                request_id=request_id,
                vendor_id=vendor_id,
            )
        except Exception:  # noqa: BLE001 - kegagalan website = produk not found
            pages = []
        pages = [page for page in (pages or []) if isinstance(page, dict) and page.get("text")]
        if not pages:
            return self._product_fallback(
                source_type="website_unavailable",
                missing_extra="product_enrichment_unavailable",
                now=now,
            )

        page_chunks: list[str] = []
        for index, page in enumerate(pages, start=1):
            page_url = page.get("final_url") or page.get("url") or "unknown"
            page_chunks.append(
                f"[Halaman {index}: {page_url}]\n{str(page.get('text') or '')}"
            )
        combined_text = "\n\n".join(page_chunks)
        primary_url = (
            pages[0].get("final_url") or pages[0].get("url") or None
        )

        try:
            raw_result = await self.product_extractor.extract(
                request=request,
                source_text=combined_text,
                source_url=primary_url,
                request_id=request_id,
                vendor_id=vendor_id,
            )
            result = (
                raw_result
                if isinstance(raw_result, ProductExtractionSchema)
                else ProductExtractionSchema.model_validate(raw_result)
            )
        except Exception:  # noqa: BLE001 - isolasi kegagalan LLM per vendor
            return self._product_fallback(
                source_type="product_extraction_failed",
                missing_extra="product_enrichment_unavailable",
                now=now,
            )

        # Provenance deterministik bila extractor kustom tidak mengisinya.
        if result.provenance is None:
            result = result.model_copy(
                update={
                    "provenance": ProvenanceRecord(
                        source_type="vendor_website",
                        source_url=primary_url,
                        retrieved_at=now,
                        confidence=None,
                        evidence_snippet=None,
                    )
                }
            )
        payload = result.model_dump(mode="json")
        if self.repository is not None and vendor_id:
            try:
                await self.repository.save_result(
                    vendor_id=vendor_id,
                    task_type=cache_task_type,
                    payload=payload,
                    expires_at=now
                    + timedelta(hours=self._product_cache_ttl_hours()),
                    provenance=payload.get("provenance"),
                )
            except Exception:  # noqa: BLE001 - cache opsional
                pass
        return payload
