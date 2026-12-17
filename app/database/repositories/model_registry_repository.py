"""Repository registry model ML (``model_registry``)."""

from datetime import datetime
from typing import Any

from pymongo import DESCENDING

from app.database.indexes import MODEL_REGISTRY
from app.database.repositories.base import BaseRepository, utcnow


class ModelRegistryRepository(BaseRepository):
    """Metadata versi artefak ``.joblib`` dan parameter kalibrasi model."""

    collection_name = MODEL_REGISTRY

    async def register(
        self,
        *,
        model_name: str,
        version: str,
        artifact_path: str,
        metadata: dict[str, Any] | None = None,
        is_active: bool = False,
    ) -> dict[str, Any]:
        now = utcnow()
        record = {
            "model_name": model_name,
            "version": version,
            "artifact_path": artifact_path,
            "metadata": metadata or {},
            "is_active": bool(is_active),
            "updated_at": now,
        }
        await self._collection.update_one(
            {"model_name": model_name, "version": version},
            {"$set": record, "$setOnInsert": {"created_at": now}},
            upsert=True,
        )
        if is_active:
            await self.set_active(model_name, version)
        stored = await self.get(model_name, version)
        assert stored is not None
        return stored

    async def get(self, model_name: str, version: str) -> dict[str, Any] | None:
        return await self._collection.find_one(
            {"model_name": model_name, "version": version}, {"_id": 0}
        )

    async def set_active(self, model_name: str, version: str) -> None:
        """Jadikan satu versi aktif; versi lain pada model yang sama dinonaktifkan."""
        await self._collection.update_many(
            {"model_name": model_name, "version": {"$ne": version}},
            {"$set": {"is_active": False, "updated_at": utcnow()}},
        )
        await self._collection.update_one(
            {"model_name": model_name, "version": version},
            {"$set": {"is_active": True, "updated_at": utcnow()}},
        )

    async def get_active(self, model_name: str) -> dict[str, Any] | None:
        cursor = (
            self._collection.find(
                {"model_name": model_name, "is_active": True}, {"_id": 0}
            )
            .sort("updated_at", DESCENDING)
            .limit(1)
        )
        rows = await cursor.to_list(length=1)
        return rows[0] if rows else None

    async def list_models(self, *, model_name: str | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {}
        if model_name:
            query["model_name"] = model_name
        cursor = self._collection.find(query, {"_id": 0}).sort("model_name", 1)
        return await cursor.to_list(length=None)
