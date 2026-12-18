"""Endpoint quote pengiriman untuk satu vendor (testing/internal, docs/05 §1)."""

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ValidationError

from app.api.auth import require_service_token
from app.config import Settings, get_settings
from app.database.mongodb import get_database
from app.database.repositories.shipping_repository import ShippingRepository
from app.database.repositories.vendor_repository import (
    VendorRepository,
    vendor_doc_to_schema,
)
from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.product import ProductExtractionSchema
from app.schemas.request import UserRequestSchema
from app.schemas.shipping import ShippingResponseSchema
from app.services.quota_service import get_quota_service
from app.services.shipping_service import ShippingService
from app.tools.district_tool import DistrictTool
from app.tools.shipping_adapter import ApiCoIdShippingAdapter
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["shipping"],
    dependencies=[Depends(require_service_token)],
)
legacy_router = APIRouter(
    prefix="/api/v1",
    tags=["shipping-legacy"],
    dependencies=[Depends(require_service_token)],
)


class ShippingQuoteRequestSchema(BaseModel):
    """Payload endpoint internal quote pengiriman untuk satu vendor."""

    vendor_id: str = Field(..., min_length=1)
    request: UserRequestSchema
    business: Optional[BusinessEnrichmentSchema] = None
    product: Optional[ProductExtractionSchema] = None


def get_vendor_repository() -> VendorRepository:
    return VendorRepository(get_database())


def get_shipping_service(
    settings: Settings = Depends(get_settings),
) -> ShippingService:
    """Rakit ShippingService dengan konfigurasi aktif (adapter opsional)."""
    db = get_database()
    quota = get_quota_service()
    adapter = None
    if (
        settings.shipping_api_key
        and settings.shipping_provider
        and settings.shipping_provider.lower() != "none"
    ):
        adapter = ApiCoIdShippingAdapter(
            api_key=settings.shipping_api_key,
            base_url=settings.shipping_base_url,
            timeout_sec=settings.shipping_timeout_sec,
            quota_service=quota,
        )
    district_tool = DistrictTool(
        base_url=settings.nominatim_base_url,
        user_agent=settings.nominatim_user_agent,
        timeout_sec=settings.places_timeout_sec,
        cache_repository=None,
        mapping_path=settings.district_code_mapping_path,
        quota_service=quota,
    )
    return ShippingService(
        shipping_repository=ShippingRepository(db),
        adapter=adapter,
        provider_name=settings.shipping_provider,
        district_tool=district_tool,
    )


@router.post("/shipping/quotes", response_model=ShippingResponseSchema)
@legacy_router.post(
    "/shipping/quote",
    response_model=ShippingResponseSchema,
    include_in_schema=False,
)
async def get_shipping_quote(
    payload: ShippingQuoteRequestSchema,
    vendors: VendorRepository = Depends(get_vendor_repository),
    service: ShippingService = Depends(get_shipping_service),
) -> dict[str, Any]:
    """Hitung quote ongkos kirim untuk 1 vendor lewat urutan validasi deterministik."""
    try:
        doc = await vendors.get_by_id(payload.vendor_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gagal membaca vendor %s", payload.vendor_id)
        raise HTTPException(
            status_code=503,
            detail=f"Database tidak dapat dijangkau: {type(exc).__name__}",
        ) from exc
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"vendor_id '{payload.vendor_id}' tidak ditemukan",
        )
    try:
        vendor = vendor_doc_to_schema(doc).model_dump(mode="json")
    except ValidationError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Dokumen vendor tidak sesuai VendorSchema ({exc.error_count()} error)",
        ) from exc

    request = payload.request.model_dump(mode="json")
    result = await service.get_quote(
        vendor=vendor,
        request=request,
        business=(
            payload.business.model_dump(mode="json") if payload.business else None
        ),
        product=(
            payload.product.model_dump(mode="json") if payload.product else None
        ),
    )
    return ShippingResponseSchema.model_validate(result).model_dump(mode="json")
