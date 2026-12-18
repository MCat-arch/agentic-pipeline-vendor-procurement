"""Orchestrasi siklus rekomendasi dan satu-satunya penulis recommendation_logs."""

from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
import uuid

from app.database.repositories.log_repository import RecommendationLogRepository
from app.graph.runner import RecommendationRunResult, run_recommendation_with_trace
from app.schemas.enums import ApiResponseStatus
from app.schemas.response import RecommendationResponseSchema
from app.utils.logging import get_logger

logger = get_logger(__name__)

RecommendationOutcome = dict[str, Any] | RecommendationRunResult
RecommendationRunner = Callable[..., Awaitable[RecommendationOutcome]]

_FAILED_RESPONSE_STATUSES = {
    ApiResponseStatus.PROCESSING_ERROR,
    ApiResponseStatus.VALIDATION_ERROR,
}


def processing_error_response(
    request_id: str, message: str = "Pipeline rekomendasi gagal diproses"
) -> dict[str, Any]:
    errors = [
        {
            "node": "recommend",
            "type": "processing_error",
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    ]
    response = RecommendationResponseSchema(
        request_id=request_id,
        status=ApiResponseStatus.PROCESSING_ERROR,
        recommendations=[],
        explanation=None,
        metadata={"error_count": len(errors), "errors": errors},
        created_at=datetime.now(timezone.utc),
    )
    return response.model_dump(mode="json")


class RecommendationService:
    """Mengelola pembuatan log, eksekusi graph, dan penulisan status akhir.

    API hanya memanggil service ini. Node graph tidak lagi menyentuh
    ``recommendation_logs`` sehingga seluruh operasi tulis dimiliki satu lapisan.
    """

    def __init__(
        self,
        log_repository: RecommendationLogRepository,
        runner: RecommendationRunner = run_recommendation_with_trace,
    ) -> None:
        self._logs = log_repository
        self._runner = runner

    async def submit(self, request_data: dict[str, Any]) -> dict[str, Any]:
        request_id = str(uuid.uuid4())
        await self._create_processing_log(request_id, request_data)

        try:
            outcome = await self._runner(request_data, request_id=request_id)
            response, execution_trace = self._normalize_outcome(outcome)
            # Memastikan status yang akan dipetakan ke HTTP adalah nilai sah.
            ApiResponseStatus(str(response.get("status")))
        except Exception as exc:  # noqa: BLE001 - error kritis menjadi processing_error
            logger.error(
                "Pipeline rekomendasi gagal untuk request %s: %s",
                request_id,
                type(exc).__name__,
            )
            response = processing_error_response(request_id)
            execution_trace = None

        await self._write_terminal_log(
            request_id=request_id,
            response=response,
            execution_trace=execution_trace,
        )
        return response

    async def get(self, request_id: str) -> dict[str, Any] | None:
        """Baca dokumen log tanpa melakukan operasi tulis."""
        return await self._logs.get_by_request_id(request_id)

    async def _create_processing_log(
        self, request_id: str, request_data: dict[str, Any]
    ) -> None:
        try:
            await self._logs.create_request(request_id, request_data)
        except Exception as exc:  # noqa: BLE001 - pencatatan log tidak menggagalkan jawaban
            logger.warning(
                "Gagal membuat recommendation_logs untuk request %s: %s",
                request_id,
                type(exc).__name__,
            )

    async def _write_terminal_log(
        self,
        *,
        request_id: str,
        response: dict[str, Any],
        execution_trace: list[dict[str, Any]] | None,
    ) -> None:
        try:
            response_status = ApiResponseStatus(str(response.get("status")))
        except ValueError:
            response_status = ApiResponseStatus.PROCESSING_ERROR

        log_status = (
            "failed" if response_status in _FAILED_RESPONSE_STATUSES else "completed"
        )
        metadata = response.get("metadata")
        errors = metadata.get("errors") if isinstance(metadata, dict) else None
        try:
            await self._logs.update_result(
                request_id=request_id,
                status=log_status,
                response=response,
                errors=errors if isinstance(errors, list) else [],
                execution_trace=execution_trace,
            )
        except Exception as exc:  # noqa: BLE001 - kegagalan log tidak menggagalkan jawaban
            logger.warning(
                "Gagal memperbarui recommendation_logs untuk request %s: %s",
                request_id,
                type(exc).__name__,
            )

    @staticmethod
    def _normalize_outcome(
        outcome: RecommendationOutcome,
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
        if isinstance(outcome, RecommendationRunResult):
            return outcome.response, outcome.execution_trace
        if isinstance(outcome, dict):
            return outcome, None
        raise TypeError("Runner mengembalikan tipe hasil yang tidak dikenal")
