"""Endpoint rekomendasi kanonik dan alias transisi."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.auth import require_service_token
from app.database.mongodb import get_database
from app.database.repositories import RecommendationLogRepository
from app.graph.runner import run_recommendation_with_trace
from app.schemas.enums import ApiResponseStatus
from app.schemas.request import UserRequestSchema
from app.schemas.response import PublicRecommendationResponse
from app.services.recommendation_service import (
    RecommendationRunner,
    RecommendationService,
    processing_error_response,
)
from app.services.response_formatter import format_public_recommendation_response
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["recommendation"],
    dependencies=[Depends(require_service_token)],
)
legacy_router = APIRouter(
    prefix="/api/v1",
    tags=["recommendation-legacy"],
    dependencies=[Depends(require_service_token)],
)

_HTTP_STATUS_BY_RESPONSE = {
    ApiResponseStatus.SUCCESS: 200,
    ApiResponseStatus.PARTIAL_SUCCESS: 200,
    ApiResponseStatus.NO_RECOMMENDATION: 200,
    ApiResponseStatus.VALIDATION_ERROR: 422,
    ApiResponseStatus.PROCESSING_ERROR: 500,
}


def get_recommendation_runner() -> RecommendationRunner:
    """Dependency runner; bisa dioverride di test."""
    return run_recommendation_with_trace


def get_log_repository() -> RecommendationLogRepository:
    return RecommendationLogRepository(get_database())


def get_recommendation_service(
    logs: RecommendationLogRepository = Depends(get_log_repository),
    runner: RecommendationRunner = Depends(get_recommendation_runner),
) -> RecommendationService:
    return RecommendationService(log_repository=logs, runner=runner)


@router.post(
    "/recommendations",
    response_model=PublicRecommendationResponse,
    responses={
        401: {"description": "Bearer token tidak ada atau tidak valid"},
        422: {"description": "Payload tidak valid atau validation_error"},
        500: {"description": "Kegagalan kritis sebelum rekomendasi terbentuk"},
    },
)
@legacy_router.post(
    "/recommend",
    response_model=PublicRecommendationResponse,
    include_in_schema=False,
    responses={
        401: {"description": "Bearer token tidak ada atau tidak valid"},
        422: {"description": "Payload tidak valid atau validation_error"},
        500: {"description": "Kegagalan kritis sebelum rekomendasi terbentuk"},
    },
)
async def recommend(
    payload: UserRequestSchema,
    service: RecommendationService = Depends(get_recommendation_service),
) -> JSONResponse:
    """Jalankan pipeline rekomendasi secara sinkron (sync-first, docs/05 §1.1)."""
    # Flow utama selalu meminta maksimal 1 vendor (internal only).
    payload_dict = payload.model_dump(mode="json")
    payload_dict["top_k"] = 1
    result = await service.submit(payload_dict)
    try:
        api_status = ApiResponseStatus(str(result.get("status")))
    except ValueError:
        api_status = ApiResponseStatus.PROCESSING_ERROR
    return JSONResponse(
        status_code=_HTTP_STATUS_BY_RESPONSE[api_status],
        content=format_public_recommendation_response(result),
    )


@router.get("/recommendations/{request_id}")
@legacy_router.get("/recommend/{request_id}", include_in_schema=False)
async def get_recommendation(
    request_id: str,
    service: RecommendationService = Depends(get_recommendation_service),
) -> JSONResponse:
    """Ambil hasil rekomendasi atau status proses yang tersimpan."""
    try:
        log = await service.get(request_id)
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Gagal membaca recommendation_logs untuk %s: %s",
            request_id,
            type(exc).__name__,
        )
        failed = processing_error_response(
            request_id, "Gagal membaca status rekomendasi"
        )
        return JSONResponse(
            status_code=500, content=format_public_recommendation_response(failed)
        )

    if log is None:
        return JSONResponse(
            status_code=404,
            content={"detail": f"request_id '{request_id}' tidak ditemukan"},
        )

    log_status = log.get("status")
    stored_response = log.get("response")
    if log_status == "processing" and not stored_response:
        return JSONResponse(
            status_code=202,
            content={"request_id": request_id, "status": "processing"},
        )
    if stored_response:
        response_status = str(stored_response.get("status") or "")
        http_status = 200
        if response_status == ApiResponseStatus.PROCESSING_ERROR.value:
            http_status = 500
        elif response_status == ApiResponseStatus.VALIDATION_ERROR.value:
            http_status = 422
        return JSONResponse(
            status_code=http_status,
            content=format_public_recommendation_response(stored_response),
        )

    failed = processing_error_response(
        request_id, "Rekomendasi tidak memiliki hasil akhir"
    )
    return JSONResponse(
        status_code=500, content=format_public_recommendation_response(failed)
    )
