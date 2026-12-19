"""Repository hasil kurasi Model 1 (``vendor_curation``)."""

from datetime import datetime
from typing import Any

from app.database.indexes import VENDOR_CURATION
from app.database.repositories.base import BaseRepository, utcnow
from app.schemas.enums import CurationStatus


class CurationRepository(BaseRepository):
    """Menyimpan status kurasi per pasangan ``(vendor_id, category)``."""

    collection_name = VENDOR_CURATION

    async def upsert_evaluation(
        self,
        *,
        vendor_id: str,
        category: str,
        status: CurationStatus | str,
        confidence: float | None = None,
        keakuratan: float | None = None,
        alasan_evaluasi: str | None = None,
        matched_keyword: str | None = None,
        model_version: str | None = None,
        evaluated_at: datetime | None = None,
    ) -> dict[str, Any]:
        status_value = status.value if isinstance(status, CurationStatus) else str(status)
        # Validasi agar nilai status selalu salah satu enum kontrak.
        CurationStatus(status_value)

        record = {
            "vendor_id": vendor_id,
            "category": category,
            "status": status_value,
            "confidence": confidence,
            "keakuratan": keakuratan,
            "alasan_evaluasi": alasan_evaluasi,
            "matched_keyword": matched_keyword,
            "model_version": model_version,
            "evaluated_at": evaluated_at or utcnow(),
        }
        await self._collection.replace_one(
            {"vendor_id": vendor_id, "category": category}, record, upsert=True
        )
        return record

    async def get_evaluation(
        self, vendor_id: str, category: str
    ) -> dict[str, Any] | None:
        return await self._collection.find_one(
            {"vendor_id": vendor_id, "category": category}, {"_id": 0}
        )

    async def list_by_status(
        self, status: CurationStatus | str, *, category: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        status_value = status.value if isinstance(status, CurationStatus) else str(status)
        CurationStatus(status_value)
        query: dict[str, Any] = {"status": status_value}
        if category:
            query["category"] = category
        cursor = self._collection.find(query, {"_id": 0}).limit(limit)
        return await cursor.to_list(length=limit)

    async def list_by_vendor(self, vendor_id: str) -> list[dict[str, Any]]:
        """Semua hasil kurasi milik satu vendor (lintas kategori)."""
        cursor = (
            self._collection.find({"vendor_id": vendor_id}, {"_id": 0}).sort(
                "category", 1
            )
        )
        return await cursor.to_list(length=None)

    async def list_valid(self, category: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return await self.list_by_status(
            CurationStatus.VALID, category=category, limit=limit
        )
