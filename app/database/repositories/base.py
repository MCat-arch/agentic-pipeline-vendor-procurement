"""Helper dasar repository MongoDB async."""

import inspect
from datetime import datetime, timezone
from typing import Any, Awaitable


def utcnow() -> datetime:
    """Waktu UTC sadar-zona untuk semua dokumen yang ditulis aplikasi."""
    return datetime.now(timezone.utc)


class BaseRepository:
    """Menyimpan referensi database dan koleksi untuk satu repository."""

    collection_name: str = ""

    def __init__(self, db: Any) -> None:
        self._db = db
        self._collection = db[self.collection_name]

    @property
    def collection(self) -> Any:
        return self._collection


async def aggregate_to_list(
    collection: Any, pipeline: list[dict[str, Any]], *, limit: int | None = None
) -> list[dict[str, Any]]:
    """Jalankan pipeline agregasi secara kompatibel lintas versi driver async.

    PyMongo >= 4.20 menjadikan ``AsyncCollection.aggregate`` coroutine yang
    menghasilkan cursor, sedangkan versi lebih lama (dan pembungkus test)
    mengembalikan cursor langsung.
    """
    cursor: Any = collection.aggregate(pipeline)
    if inspect.isawaitable(cursor):
        cursor = await cursor
    return await cursor.to_list(length=limit)
