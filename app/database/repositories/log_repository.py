"""Repository log rekomendasi & status job async (``recommendation_logs``)."""

from typing import Any

from pymongo import DESCENDING

from app.database.indexes import RECOMMENDATION_LOGS
from app.database.repositories.base import BaseRepository, utcnow


class RecommendationLogRepository(BaseRepository):
    """Menyimpan request, status pemrosesan, dan respons final per ``request_id``.

    Status log internal: ``processing`` -> ``completed`` | ``failed``.
    (Berbeda dari ``ApiResponseStatus`` yang dipakai pada respons HTTP.)
    """

    collection_name = RECOMMENDATION_LOGS

    async def create_request(
        self, request_id: str, request_payload: dict[str, Any]
    ) -> dict[str, Any]:
        now = utcnow()
        doc = {
            "request_id": request_id,
            "status": "processing",
            "request": request_payload,
            "response": None,
            "errors": [],
            "created_at": now,
            "updated_at": now,
            "completed_at": None,
        }
        await self._collection.update_one(
            {"request_id": request_id}, {"$setOnInsert": doc}, upsert=True
        )
        existing = await self.get_by_request_id(request_id)
        assert existing is not None
        return existing

    async def update_result(
        self,
        request_id: str,
        *,
        status: str,
        response: dict[str, Any] | None = None,
        errors: list[dict[str, Any]] | None = None,
        execution_trace: list[dict[str, Any]] | None = None,
    ) -> None:
        if status not in {"processing", "completed", "failed"}:
            raise ValueError(f"Status log tidak dikenal: {status!r}")
        now = utcnow()
        fields: dict[str, Any] = {"status": status, "updated_at": now}
        if response is not None:
            fields["response"] = response
        if errors is not None:
            fields["errors"] = errors
        if execution_trace is not None:
            fields["execution_trace"] = execution_trace
        if status in {"completed", "failed"}:
            fields["completed_at"] = now
        await self._collection.update_one({"request_id": request_id}, {"$set": fields})

    async def mark_failed(
        self, request_id: str, errors: list[dict[str, Any]] | None = None
    ) -> None:
        await self.update_result(request_id, status="failed", errors=errors)

    async def get_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        return await self._collection.find_one({"request_id": request_id}, {"_id": 0})

    async def list_recent(self, *, limit: int = 25) -> list[dict[str, Any]]:
        cursor = (
            self._collection.find({}, {"_id": 0})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)
