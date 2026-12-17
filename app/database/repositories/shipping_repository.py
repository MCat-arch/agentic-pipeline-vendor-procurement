"""Repository quote ongkos kirim (``shipping_quotes``)."""

from typing import Any

from pymongo import DESCENDING

from app.database.indexes import SHIPPING_QUOTES
from app.database.repositories.base import BaseRepository, utcnow


class ShippingRepository(BaseRepository):
    """Menyimpan quote bertanggal + idempotency key agar tidak menagih API dua kali.

    Quote pertama untuk sebuah ``idempotency_key`` yang menang; pemanggilan
    ulang mengembalikan quote yang sudah tersimpan tanpa menimpa.
    """

    collection_name = SHIPPING_QUOTES

    async def get_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        return await self._collection.find_one(
            {"idempotency_key": idempotency_key}, {"_id": 0}
        )

    async def get_by_quote_id(self, quote_id: str) -> dict[str, Any] | None:
        return await self._collection.find_one({"quote_id": quote_id}, {"_id": 0})

    async def save_quote(self, quote: dict[str, Any]) -> dict[str, Any]:
        """Simpan quote; bila ``idempotency_key`` sudah ada, kembalikan yang lama."""
        key = quote.get("idempotency_key")
        if not key:
            raise ValueError("Quote wajib memiliki 'idempotency_key'")
        doc = dict(quote)
        doc.pop("_id", None)
        doc.setdefault("quoted_at", utcnow())
        doc.setdefault("saved_at", utcnow())
        await self._collection.update_one(
            {"idempotency_key": key}, {"$setOnInsert": doc}, upsert=True
        )
        existing = await self.get_by_idempotency_key(key)
        assert existing is not None
        return existing

    async def list_recent(self, *, limit: int = 25) -> list[dict[str, Any]]:
        cursor = (
            self._collection.find({}, {"_id": 0})
            .sort("quoted_at", DESCENDING)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)
