import asyncio
from datetime import datetime, timezone

import certifi
from fastapi import APIRouter, Depends
from pymongo import AsyncMongoClient

from app.config import Settings, get_settings
from app.models.model_loader import model_loader

router = APIRouter(prefix="/api/v1", tags=["health"])

DATABASE_PING_TIMEOUT_SEC = 1.5


async def _database_health(settings: Settings) -> dict:
    """Ping MongoDB dengan timeout singkat; kegagalan tidak menjatuhkan /health."""
    client = None
    try:
        client = AsyncMongoClient(
            settings.mongodb_uri,
            tlsCAFile=certifi.where(),
            serverSelectionTimeoutMS=int(DATABASE_PING_TIMEOUT_SEC * 1000),
            connectTimeoutMS=int(DATABASE_PING_TIMEOUT_SEC * 1000),
        )
        await asyncio.wait_for(
            client.admin.command("ping"), timeout=DATABASE_PING_TIMEOUT_SEC
        )
        return {"connected": True, "status": "ok", "database": settings.mongodb_db_name}
    except Exception as exc:  # noqa: BLE001 - health check tidak boleh melempar
        return {
            "connected": False,
            "status": "unavailable",
            "database": settings.mongodb_db_name,
            "reason": type(exc).__name__,
        }
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:  # noqa: BLE001
                pass


@router.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict:
    """Return service health, database connectivity, and model status."""
    models = model_loader.info()
    database = await _database_health(settings)
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "shipping_provider": settings.shipping_provider,
        "database": database,
        "models": {
            "curation_loaded": models["curation"]["loaded"],
            "ranking_loaded": models["ranking"]["loaded"],
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
