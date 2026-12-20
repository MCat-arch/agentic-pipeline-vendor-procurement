"""Inisialisasi MongoDB otomatis, idempoten, dan aman dari konkurensi worker."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import os
from typing import Any, Callable, Coroutine

from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.database.indexes import (
    VENDORS,
    VECTOR_INDEX_NAME,
    ensure_all_indexes,
    ensure_vendors_vector_index,
)
from app.database.mongodb import connect_mongodb
from app.utils.logging import get_logger

logger = get_logger(__name__)

SYSTEM_METADATA_COLLECTION = "system_metadata"
SEED_STATUS_DOC_ID = "vendor_seed_status"
BOOTSTRAP_LOCK_DOC_ID = "mongodb_bootstrap_lock"


def _run_seed_script() -> None:
    """Jalankan fungsi main() dari scripts/seed_mongodb_vectors.py tanpa duplikasi."""
    from scripts.seed_mongodb_vectors import main as seed_main

    seed_main()


async def _acquire_bootstrap_lock(
    db: AsyncDatabase,
    owner: str,
    ttl_sec: int = 300,
) -> bool:
    """Ambil lock atomik di MongoDB agar seeding tidak berjalan bersamaan antar worker."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=ttl_sec)
    coll = db[SYSTEM_METADATA_COLLECTION]

    try:
        await coll.insert_one(
            {
                "_id": BOOTSTRAP_LOCK_DOC_ID,
                "owner": owner,
                "acquired_at": now,
                "expires_at": expires_at,
            }
        )
        return True
    except DuplicateKeyError:
        existing = await coll.find_one({"_id": BOOTSTRAP_LOCK_DOC_ID})
        if existing and existing.get("expires_at"):
            exp = existing["expires_at"]
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if exp < now:
                res = await coll.replace_one(
                    {"_id": BOOTSTRAP_LOCK_DOC_ID, "expires_at": existing["expires_at"]},
                    {
                        "_id": BOOTSTRAP_LOCK_DOC_ID,
                        "owner": owner,
                        "acquired_at": now,
                        "expires_at": expires_at,
                    },
                )
                return res.modified_count == 1
        return False


async def _release_bootstrap_lock(db: AsyncDatabase, owner: str) -> None:
    await db[SYSTEM_METADATA_COLLECTION].delete_one(
        {"_id": BOOTSTRAP_LOCK_DOC_ID, "owner": owner}
    )


async def wait_for_vector_index_ready(
    db: AsyncDatabase,
    index_name: str = VECTOR_INDEX_NAME,
    timeout_sec: float = 60.0,
    poll_interval_sec: float = 2.0,
) -> None:
    """Pastikan Atlas Vector Search Index benar-benar READY sebelum menerima request."""
    vendors_coll = db[VENDORS]
    deadline = asyncio.get_running_loop().time() + timeout_sec

    while True:
        try:
            cursor = await vendors_coll.list_search_indexes(name=index_name)
            indexes = await cursor.to_list(length=5)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Gagal memeriksa status Vector Search Index '{index_name}': {type(exc).__name__}"
            ) from exc

        if indexes:
            idx = indexes[0]
            status = str(idx.get("status") or "").upper()
            queryable = bool(idx.get("queryable", False))
            if status == "READY" or queryable:
                logger.info("Vector Search Index '%s' sudah siap (status=%s).", index_name, status or "READY")
                return
            if status == "FAILED":
                raise RuntimeError(
                    f"Vector Search Index '{index_name}' gagal dibangun (status=FAILED)."
                )

        if asyncio.get_running_loop().time() >= deadline:
            raise RuntimeError(
                f"Vector Search Index '{index_name}' belum siap dalam {timeout_sec:.0f} detik."
            )

        await asyncio.sleep(poll_interval_sec)


async def initialize_mongodb(
    *,
    seed_runner: Callable[[], None] = _run_seed_script,
    vector_ready_timeout_sec: float = 60.0,
    vector_poll_interval_sec: float = 2.0,
    lock_wait_timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Hubungkan ke MongoDB, pastikan index & seeding idempoten, dan tunggu Vector Index siap."""
    settings = get_settings()
    try:
        db = await connect_mongodb()
    except Exception as exc:
        logger.error("Koneksi MongoDB gagal: %s", type(exc).__name__)
        raise RuntimeError(
            f"Tidak dapat terhubung ke MongoDB ({settings.mongodb_db_name}): {type(exc).__name__}"
        ) from exc

    logger.info("Koneksi MongoDB berhasil (database=%s).", settings.mongodb_db_name)

    owner = f"pid-{os.getpid()}-{id(asyncio.current_task())}"
    lock_deadline = asyncio.get_running_loop().time() + lock_wait_timeout_sec
    acquired = await _acquire_bootstrap_lock(db, owner=owner)
    while not acquired:
        if asyncio.get_running_loop().time() >= lock_deadline:
            raise RuntimeError("Timeout menunggu lock inisialisasi MongoDB dari worker lain.")
        await asyncio.sleep(1.0)
        acquired = await _acquire_bootstrap_lock(db, owner=owner)

    seeded = False
    try:
        meta_coll = db[SYSTEM_METADATA_COLLECTION]
        vendors_coll = db[VENDORS]

        seed_marker = await meta_coll.find_one({"_id": SEED_STATUS_DOC_ID})
        vendor_count = await vendors_coll.count_documents({})
        marker_completed = bool(seed_marker and seed_marker.get("status") == "completed")

        if vendor_count == 0:
            logger.info("Database baru terdeteksi (koleksi vendors kosong).")
        elif not marker_completed:
            logger.info(
                "Data vendor terisi sebagian (%d dokumen) tanpa penanda selesai; melanjutkan upsert aman.",
                vendor_count,
            )

        created_indexes = await ensure_all_indexes(db)
        logger.info(
            "Index MongoDB siap pada %d koleksi.",
            len(created_indexes),
        )

        if vendor_count == 0 or not marker_completed:
            logger.info("Seeding vendor dimulai menggunakan scripts/seed_mongodb_vectors.py...")
            await asyncio.to_thread(seed_runner)
            final_count = await vendors_coll.count_documents({})
            await meta_coll.replace_one(
                {"_id": SEED_STATUS_DOC_ID},
                {
                    "_id": SEED_STATUS_DOC_ID,
                    "status": "completed",
                    "vendor_count": final_count,
                    "updated_at": datetime.now(timezone.utc),
                },
                upsert=True,
            )
            seeded = True
            logger.info("Seeding selesai. Total vendor di database: %d.", final_count)
        else:
            logger.info(
                "Seeding dilewati karena data sudah tersedia (%d vendor).",
                vendor_count,
            )

        vector_status = await ensure_vendors_vector_index(
            vendors_coll, settings.embedding_dimensions
        )
        logger.info(
            "Status Vector Search Index '%s': %s.",
            VECTOR_INDEX_NAME,
            vector_status,
        )
        await wait_for_vector_index_ready(
            db,
            index_name=VECTOR_INDEX_NAME,
            timeout_sec=vector_ready_timeout_sec,
            poll_interval_sec=vector_poll_interval_sec,
        )
        logger.info("Inisialisasi MongoDB selesai.")
        return {
            "database": settings.mongodb_db_name,
            "seeded": seeded,
            "vendor_count": await vendors_coll.count_documents({}),
            "vector_index_status": vector_status,
        }
    finally:
        await _release_bootstrap_lock(db, owner=owner)
