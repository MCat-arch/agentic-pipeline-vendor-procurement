"""Repository cache hasil enrichment (``vendor_enrichment``)."""

from datetime import datetime, timezone
from typing import Any

from app.database.indexes import VENDOR_ENRICHMENT
from app.database.repositories.base import BaseRepository, utcnow


def _ensure_utc(value: datetime) -> datetime:
    """Anggap datetime naive (hasil baca pymongo) sebagai UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class EnrichmentRepository(BaseRepository):
    """Cache terstruktur untuk Business & Product enrichment.

    Dokumen disimpan per ``(vendor_id, task_type)`` dengan ``payload`` berisi
    hasil yang sudah tervalidasi (mis. dump ``BusinessEnrichmentSchema`` /
    ``ProductExtractionSchema``). ``expires_at`` diisi untuk data yang cepat
    berubah (rating, jam buka, harga); indeks TTL MongoDB menghapusnya otomatis.
    """

    collection_name = VENDOR_ENRICHMENT

    async def save_result(
        self,
        *,
        vendor_id: str,
        task_type: str,
        payload: dict[str, Any],
        expires_at: datetime | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not vendor_id or not task_type:
            raise ValueError("vendor_id dan task_type wajib diisi")
        now = utcnow()
        doc = {
            "vendor_id": vendor_id,
            "task_type": task_type,
            "payload": payload,
            "provenance": provenance,
            "expires_at": _ensure_utc(expires_at) if expires_at else None,
            "updated_at": now,
        }
        await self._collection.replace_one(
            {"vendor_id": vendor_id, "task_type": task_type}, doc, upsert=True
        )
        return doc

    async def get_result(
        self,
        vendor_id: str,
        task_type: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Ambil hasil cache; kembalikan ``None`` bila sudah kedaluwarsa."""
        doc = await self._collection.find_one(
            {"vendor_id": vendor_id, "task_type": task_type}, {"_id": 0}
        )
        if doc is None:
            return None
        expires_at = doc.get("expires_at")
        if expires_at is not None:
            expires_at = _ensure_utc(expires_at)
            current = _ensure_utc(now or utcnow())
            if expires_at <= current:
                return None
        return doc

    async def list_by_vendor(
        self, vendor_id: str, *, now: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Semua cache enrichment yang masih berlaku milik satu vendor."""
        cursor = self._collection.find({"vendor_id": vendor_id}, {"_id": 0})
        docs = await cursor.to_list(length=None)
        current = _ensure_utc(now or utcnow())
        active: list[dict[str, Any]] = []
        for doc in docs:
            expires_at = doc.get("expires_at")
            if expires_at is not None and _ensure_utc(expires_at) <= current:
                continue
            active.append(doc)
        return active

    async def delete_result(self, vendor_id: str, task_type: str) -> bool:
        result = await self._collection.delete_one(
            {"vendor_id": vendor_id, "task_type": task_type}
        )
        return bool(result.deleted_count)
