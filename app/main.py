from contextlib import asynccontextmanager
import re
import uuid
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.discovery import router as discovery_router
from app.api.health import public_router as health_public_router
from app.api.health import router as health_router
from app.api.models import router as models_router
from app.api.recommendation import legacy_router as legacy_recommendation_router
from app.api.recommendation import router as recommendation_router
from app.api.shipping import legacy_router as legacy_shipping_router
from app.api.shipping import router as shipping_router
from app.api.vendors import router as vendors_router
from app.config import Settings, get_settings
from app.database.bootstrap import initialize_mongodb
from app.database.mongodb import close_mongodb
from app.models.model_loader import model_loader
from app.utils.logging import configure_logging, get_logger

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_DISABLED_DOC_PATHS = frozenset(
    {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
)
logger = get_logger(__name__)


def _normalize_request_id(value: str | None) -> str:
    """Terima X-Request-ID hanya dengan format aman; selain itu buat UUID."""
    if value and _REQUEST_ID_PATTERN.fullmatch(value):
        return value
    return str(uuid.uuid4())


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Bangun aplikasi FastAPI orchestrator dengan konfigurasi eksplisit."""
    active_settings = settings if settings is not None else get_settings()
    configure_logging(active_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Manage startup and shutdown resources."""
        logger.info(
            "Starting %s v%s (%s)",
            active_settings.app_name,
            active_settings.app_version,
            active_settings.app_env,
        )
        # Muat artefak Model 1 & Model 2 satu kali; loader tidak melempar error
        # bila artefak hilang/rusak (status dilaporkan lewat /health & /models).
        model_loader.load()
        await initialize_mongodb()
        yield
        await close_mongodb()
        logger.info("Shutting down %s", active_settings.app_name)

    docs_enabled = active_settings.expose_api_docs
    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    application.state.settings = active_settings

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next):
        """Pasang X-Request-ID dan tutup docs juga saat Gradio di-mount di /."""
        request_id = _normalize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        if not docs_enabled and request.url.path in _DISABLED_DOC_PATHS:
            response = JSONResponse(status_code=404, content={"detail": "Not Found"})
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    application.include_router(health_public_router)
    application.include_router(health_router)
    application.include_router(models_router)
    application.include_router(recommendation_router)
    application.include_router(discovery_router)
    application.include_router(vendors_router)
    application.include_router(shipping_router)

    if active_settings.enable_legacy_routes:
        application.include_router(legacy_recommendation_router)
        application.include_router(legacy_shipping_router)

    return application


settings = get_settings()
app = create_app(settings)
