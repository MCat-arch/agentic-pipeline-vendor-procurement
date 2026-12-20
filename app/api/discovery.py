"""Endpoint AI Discovery: kandidat vendor eksternal Google Places."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.auth import require_service_token
from app.database.mongodb import get_database
from app.database.repositories import RecommendationLogRepository
from app.graph.runner import run_ai_discovery_with_trace
from app.schemas.enums import ApiResponseStatus
from app.schemas.request import UserRequestSchema
from app.schemas.response import AiDiscoveryResponse
from app.services.recommendation_service import (
    RecommendationRunner,
    RecommendationService,
)
from app.services.response_formatter import format_ai_discovery_response

router = APIRouter(
    prefix="/api/v1",
    tags=["ai-discovery"],
    dependencies=[Depends(require_service_token)],
)

_HTTP_STATUS_BY_RESPONSE = {
    ApiResponseStatus.SUCCESS: 200,
    ApiResponseStatus.PARTIAL_SUCCESS: 200,
    ApiResponseStatus.NO_RECOMMENDATION: 200,
    ApiResponseStatus.VALIDATION_ERROR: 422,
    ApiResponseStatus.PROCESSING_ERROR: 500,
}

MAX_DISCOVERY_TOP_K = 3


def get_discovery_runner() -> RecommendationRunner:
    """Dependency runner AI discovery; bisa dioverride di test."""
    return run_ai_discovery_with_trace


def get_discovery_log_repository() -> RecommendationLogRepository:
    return RecommendationLogRepository(get_database())


def get_discovery_service(
    logs: RecommendationLogRepository = Depends(get_discovery_log_repository),
    runner: RecommendationRunner = Depends(get_discovery_runner),
) -> RecommendationService:
    return RecommendationService(log_repository=logs, runner=runner)


@router.post(
    "/ai-discovery",
    response_model=AiDiscoveryResponse,
    responses={
        401: {"description": "Bearer token tidak ada atau tidak valid"},
        422: {"description": "Payload tidak valid atau validation_error"},
        500: {"description": "Kegagalan kritis sebelum rekomendasi terbentuk"},
    },
)
async def ai_discovery(
    payload: UserRequestSchema,
    service: RecommendationService = Depends(get_discovery_service),
) -> JSONResponse:
    """Jalankan full pipeline dengan kandidat Google Places (default/maks top_k=3)."""
    payload_dict = payload.model_dump(mode="json")
    try:
        requested_top_k = int(payload_dict.get("top_k") or MAX_DISCOVERY_TOP_K)
    except (TypeError, ValueError):
        requested_top_k = MAX_DISCOVERY_TOP_K
    payload_dict["top_k"] = max(1, min(MAX_DISCOVERY_TOP_K, requested_top_k))
    # Penanda mode/route pada recommendation_logs (tidak menulis ke vendors).
    payload_dict["_route"] = "ai_discovery"

    result = await service.submit(payload_dict)
    try:
        api_status = ApiResponseStatus(str(result.get("status")))
    except ValueError:
        api_status = ApiResponseStatus.PROCESSING_ERROR
    return JSONResponse(
        status_code=_HTTP_STATUS_BY_RESPONSE[api_status],
        content=format_ai_discovery_response(result),
    )
