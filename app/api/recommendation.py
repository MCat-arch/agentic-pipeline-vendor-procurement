"""Endpoint pipeline rekomendasi (POST /recommend, GET /recommend/{request_id})."""

import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.database.mongodb import get_database
from app.database.repositories import RecommendationLogRepository
from app.graph.runner import run_recommendation
from app.schemas.enums import ApiResponseStatus
from app.schemas.request import UserRequestSchema
from app.schemas.response import RecommendationResponseSchema
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["recommendation"])

RecommendationRunner = Callable[..., Awaitable[dict[str, Any]]]

_HTTP_STATUS_BY_RESPONSE = {
    ApiResponseStatus.SUCCESS: 200,
    ApiResponseStatus.PARTIAL_SUCCESS: 200,
    ApiResponseStatus.NO_RECOMMENDATION: 200,
    ApiResponseStatus.VALIDATION_ERROR: 422,
    ApiResponseStatus.PROCESSING_ERROR: 500,
}


def get_recommendation_runner() -> RecommendationRunner:
    """Dependency runner; bisa dioverride di test."""
    return run_recommendation


def get_log_repository() -> RecommendationLogRepository:
    return RecommendationLogRepository(get_database())


@router.post(
    "/recommend",
    response_model=RecommendationResponseSchema,
    responses={
        422: {"description": "Payload tidak valid atau validation_error"},
        500: {"description": "Kegagalan kritis sebelum rekomendasi terbentuk"},
    },
)
async def recommend(
    payload: UserRequestSchema,
    runner: RecommendationRunner = Depends(get_recommendation_runner),
    logs: RecommendationLogRepository = Depends(get_log_repository),
) -> JSONResponse:
    """Jalankan pipeline rekomendasi secara sinkron (sync-first, docs/05 §1.1)."""
    request_id = str(uuid.uuid4())
    request_data = payload.model_dump(mode="json")

    # Log dibuat sejak hari pertama agar migrasi ke 202 Accepted tinggal ubah
    # lapisan HTTP; kegagalan mencatat log tidak boleh menggagalkan jawaban.
    try:
        await logs.create_request(request_id, request_data)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gagal membuat recommendation_logs: %s: %s", type(exc).__name__, exc)

    try:
        result = await runner(request_data, request_id=request_id)
    except Exception as exc:  # noqa: BLE001 - error kritis -> processing_error 500
        logger.exception("Pipeline rekomendasi gagal untuk request %s", request_id)
        errors = [
            {
                "node": "recommend",
                "type": "processing_error",
                "message": f"{type(exc).__name__}: {exc}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ]
        try:
            await logs.mark_failed(request_id, errors)
        except Exception:  # noqa: BLE001
            logger.warning("Gagal menandai log gagal untuk request %s", request_id)
        failed = RecommendationResponseSchema(
            request_id=request_id,
            status=ApiResponseStatus.PROCESSING_ERROR,
            recommendations=[],
            explanation=None,
            metadata={"error_count": len(errors), "errors": errors},
            created_at=datetime.now(timezone.utc),
        )
        return JSONResponse(status_code=500, content=failed.model_dump(mode="json"))

    try:
        api_status = ApiResponseStatus(str(result.get("status")))
    except ValueError:
        api_status = ApiResponseStatus.PROCESSING_ERROR
    return JSONResponse(
        status_code=_HTTP_STATUS_BY_RESPONSE[api_status],
        content=result,
    )


@router.get("/recommend/{request_id}")
async def get_recommendation(
    request_id: str,
    logs: RecommendationLogRepository = Depends(get_log_repository),
) -> JSONResponse:
    """Ambil hasil rekomendasi atau status proses yang tersimpan."""
    try:
        log = await logs.get_by_request_id(request_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gagal membaca recommendation_logs untuk %s", request_id)
        failed = RecommendationResponseSchema(
            request_id=request_id,
            status=ApiResponseStatus.PROCESSING_ERROR,
            recommendations=[],
            metadata={"error": f"{type(exc).__name__}: {exc}"},
            created_at=datetime.now(timezone.utc),
        )
        return JSONResponse(status_code=500, content=failed.model_dump(mode="json"))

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
        return JSONResponse(status_code=http_status, content=stored_response)

    errors = log.get("errors") or []
    failed = RecommendationResponseSchema(
        request_id=request_id,
        status=ApiResponseStatus.PROCESSING_ERROR,
        recommendations=[],
        metadata={"error_count": len(errors), "errors": errors},
        created_at=datetime.now(timezone.utc),
    )
    return JSONResponse(status_code=500, content=failed.model_dump(mode="json"))
