"""Endpoint profil vendor tersimpan (docs/05 §1)."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from app.api.auth import require_service_token
from app.database.mongodb import get_database
from app.database.repositories.curation_repository import CurationRepository
from app.database.repositories.enrichment_repository import EnrichmentRepository
from app.database.repositories.vendor_repository import (
    VendorRepository,
    vendor_doc_to_schema,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["vendors"],
    dependencies=[Depends(require_service_token)],
)


def get_vendor_repository() -> VendorRepository:
    return VendorRepository(get_database())


def get_curation_repository() -> CurationRepository:
    return CurationRepository(get_database())


def get_enrichment_repository() -> EnrichmentRepository:
    return EnrichmentRepository(get_database())


@router.get("/vendors/{vendor_id}")
async def get_vendor_profile(
    vendor_id: str,
    vendors: VendorRepository = Depends(get_vendor_repository),
    curation: CurationRepository = Depends(get_curation_repository),
    enrichment: EnrichmentRepository = Depends(get_enrichment_repository),
) -> dict[str, Any]:
    """Profil vendor + riwayat kurasi + cache enrichment yang masih berlaku."""
    try:
        doc = await vendors.get_by_id(vendor_id)
    except Exception as exc:  # noqa: BLE001 - database tidak terjangkau
        logger.exception("Gagal membaca vendor %s", vendor_id)
        raise HTTPException(
            status_code=503,
            detail=f"Database tidak dapat dijangkau: {type(exc).__name__}",
        ) from exc

    if doc is None:
        raise HTTPException(
            status_code=404, detail=f"vendor_id '{vendor_id}' tidak ditemukan"
        )

    try:
        vendor = vendor_doc_to_schema(doc).model_dump(mode="json")
    except ValidationError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Dokumen vendor tidak sesuai VendorSchema "
                f"({exc.error_count()} error)"
            ),
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gagal memvalidasi vendor %s", vendor_id)
        raise HTTPException(
            status_code=500,
            detail=f"Gagal memvalidasi vendor: {type(exc).__name__}",
        ) from exc

    # Data pendukung bersifat pelengkap: kegagalan kueri tidak menghilangkan profil.
    try:
        curation_rows = await curation.list_by_vendor(vendor_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gagal membaca vendor_curation %s: %s", vendor_id, exc)
        curation_rows = []
    try:
        enrichment_rows = await enrichment.list_by_vendor(vendor_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gagal membaca vendor_enrichment %s: %s", vendor_id, exc)
        enrichment_rows = []

    return {
        "vendor": vendor,
        "curation": curation_rows,
        "enrichment": [
            {
                "task_type": row.get("task_type"),
                "payload": row.get("payload"),
                "provenance": row.get("provenance"),
                "updated_at": row.get("updated_at"),
                "expires_at": row.get("expires_at"),
            }
            for row in enrichment_rows
        ],
    }
