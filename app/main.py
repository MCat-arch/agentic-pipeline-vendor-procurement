from contextlib import asynccontextmanager
import uuid
from fastapi import FastAPI, Request

from app.api.health import router as health_router
from app.api.models import router as models_router
from app.api.recommendation import router as recommendation_router
from app.api.shipping import router as shipping_router
from app.api.vendors import router as vendors_router
from app.config import get_settings
from app.models.model_loader import model_loader
from app.utils.logging import configure_logging, get_logger

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown resources."""
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.app_env)
    # Muat artefak Model 1 & Model 2 satu kali; loader tidak melempar error
    # bila artefak hilang/rusak (status dilaporkan lewat /health & /models).
    model_loader.load()
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    """Attach a unique X-Request-ID to every request/response."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(health_router)
app.include_router(models_router)
app.include_router(recommendation_router)
app.include_router(vendors_router)
app.include_router(shipping_router)
