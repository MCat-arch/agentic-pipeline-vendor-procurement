from datetime import datetime, timezone
from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.models.model_loader import model_loader

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict:
    """Return service health, configuration readiness, and model status."""
    models = model_loader.info()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "shipping_provider": settings.shipping_provider,
        "models": {
            "curation_loaded": models["curation"]["loaded"],
            "ranking_loaded": models["ranking"]["loaded"],
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
