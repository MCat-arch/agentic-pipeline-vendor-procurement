"""Antarmuka integrasi agar orkestrator dapat dipasang sebagai service di backend utama."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.api.discovery import router as discovery_router
from app.api.health import router as health_router
from app.api.models import router as models_router
from app.api.recommendation import router as recommendation_router
from app.api.shipping import router as shipping_router
from app.api.vendors import router as vendors_router
from app.config import get_settings
from app.database.bootstrap import initialize_mongodb
from app.database.mongodb import close_mongodb, get_database
from app.database.repositories.log_repository import RecommendationLogRepository
from app.models.model_loader import model_loader
from app.schemas.request import UserRequestSchema
from app.services.recommendation_service import RecommendationService
from app.services.response_formatter import format_public_recommendation_response
from app.utils.logging import configure_logging


def startup_orchestrator() -> None:
    """Inisialisasi logging dan muat artefak model ML saat startup backend utama."""
    settings = get_settings()
    configure_logging(settings.log_level)
    model_loader.load()


async def startup_orchestrator_async() -> None:
    """Inisialisasi lengkap (logging, model ML, dan MongoDB) untuk lifespan async."""
    startup_orchestrator()
    await initialize_mongodb()


async def shutdown_orchestrator_async() -> None:
    """Tutup koneksi MongoDB saat shutdown backend utama."""
    await close_mongodb()


def get_orchestrator_routers(
    include_health: bool = False,
    include_models: bool = True,
    include_vendors: bool = True,
    include_shipping: bool = True,
) -> list[APIRouter]:
    """Kembalikan daftar router FastAPI orkestrator untuk dipasang di app utama."""
    routers: list[APIRouter] = [recommendation_router, discovery_router]
    if include_vendors:
        routers.append(vendors_router)
    if include_shipping:
        routers.append(shipping_router)
    if include_models:
        routers.append(models_router)
    if include_health:
        routers.append(health_router)
    return routers


async def run_recommendation_service(
    payload: UserRequestSchema | dict[str, Any],
) -> dict[str, Any]:
    """Jalankan pipeline rekomendasi langsung sebagai service Python tanpa HTTP/token."""
    request_model = (
        payload
        if isinstance(payload, UserRequestSchema)
        else UserRequestSchema.model_validate(payload)
    )
    service = RecommendationService(log_repository=RecommendationLogRepository(db=get_database()))
    raw_result = await service.submit(request_model.model_dump(mode="python"))
    return format_public_recommendation_response(raw_result)
