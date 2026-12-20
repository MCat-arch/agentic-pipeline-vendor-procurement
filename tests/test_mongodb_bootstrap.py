from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.database.bootstrap import (
    BOOTSTRAP_LOCK_DOC_ID,
    SEED_STATUS_DOC_ID,
    SYSTEM_METADATA_COLLECTION,
    initialize_mongodb,
)
from app.database.indexes import VENDORS


class _FakeCursor:
    def __init__(self, docs: list[dict]):
        self._docs = docs

    async def to_list(self, length: int = 5):
        return self._docs[:length]


def _make_fake_db(
    *,
    vendor_count: int = 0,
    seed_marker: dict | None = None,
    vector_index_docs: list[dict] | None = None,
):
    meta_coll = MagicMock()
    meta_coll.insert_one = AsyncMock(return_value=None)
    meta_coll.delete_one = AsyncMock(return_value=None)
    meta_coll.find_one = AsyncMock(return_value=seed_marker)
    meta_coll.replace_one = AsyncMock(return_value=None)

    vendors_coll = MagicMock()
    vendors_coll.count_documents = AsyncMock(return_value=vendor_count)
    idx_docs = (
        vector_index_docs
        if vector_index_docs is not None
        else [{"name": "vendor_vector_index", "status": "READY", "queryable": True}]
    )
    vendors_coll.list_search_indexes = AsyncMock(return_value=_FakeCursor(idx_docs))

    collections = {
        SYSTEM_METADATA_COLLECTION: meta_coll,
        VENDORS: vendors_coll,
    }
    db = MagicMock()
    db.__getitem__.side_effect = lambda name: collections[name]
    return db, meta_coll, vendors_coll


@pytest.mark.asyncio
async def test_bootstrap_new_empty_db_runs_indexes_and_seeding():
    db, meta_coll, vendors_coll = _make_fake_db(vendor_count=0, seed_marker=None)
    vendors_coll.count_documents = AsyncMock(side_effect=[0, 120, 120])
    seed_calls = []

    with (
        patch("app.database.bootstrap.connect_mongodb", new=AsyncMock(return_value=db)),
        patch("app.database.bootstrap.ensure_all_indexes", new=AsyncMock(return_value={"vendors": ["id_1"]})) as mock_idx,
        patch("app.database.bootstrap.ensure_vendors_vector_index", new=AsyncMock(return_value="created")) as mock_vec,
    ):
        result = await initialize_mongodb(
            seed_runner=lambda: seed_calls.append(1),
            vector_ready_timeout_sec=1.0,
            vector_poll_interval_sec=0.01,
        )

    assert len(seed_calls) == 1
    assert result["seeded"] is True
    assert result["vendor_count"] == 120
    mock_idx.assert_awaited_once()
    mock_vec.assert_awaited_once()
    meta_coll.replace_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_bootstrap_skips_seeding_when_data_and_marker_exist():
    marker = {"_id": SEED_STATUS_DOC_ID, "status": "completed", "vendor_count": 120}
    db, meta_coll, _ = _make_fake_db(vendor_count=120, seed_marker=marker)
    seed_calls = []

    with (
        patch("app.database.bootstrap.connect_mongodb", new=AsyncMock(return_value=db)),
        patch("app.database.bootstrap.ensure_all_indexes", new=AsyncMock(return_value={"vendors": ["id_1"]})),
        patch("app.database.bootstrap.ensure_vendors_vector_index", new=AsyncMock(return_value="exists")),
    ):
        result = await initialize_mongodb(
            seed_runner=lambda: seed_calls.append(1),
            vector_ready_timeout_sec=1.0,
            vector_poll_interval_sec=0.01,
        )

    assert seed_calls == []
    assert result["seeded"] is False
    assert result["vendor_count"] == 120
    meta_coll.replace_one.assert_not_awaited()


@pytest.mark.asyncio
async def test_bootstrap_restart_does_not_reseed():
    marker = {"_id": SEED_STATUS_DOC_ID, "status": "completed", "vendor_count": 50}
    db, _, _ = _make_fake_db(vendor_count=50, seed_marker=marker)
    seed_calls = []

    with (
        patch("app.database.bootstrap.connect_mongodb", new=AsyncMock(return_value=db)),
        patch("app.database.bootstrap.ensure_all_indexes", new=AsyncMock(return_value={})),
        patch("app.database.bootstrap.ensure_vendors_vector_index", new=AsyncMock(return_value="exists")),
    ):
        await initialize_mongodb(seed_runner=lambda: seed_calls.append(1))
        await initialize_mongodb(seed_runner=lambda: seed_calls.append(1))

    assert seed_calls == []


@pytest.mark.asyncio
async def test_bootstrap_mongodb_unreachable_raises_clear_error():
    with patch(
        "app.database.bootstrap.connect_mongodb",
        new=AsyncMock(side_effect=ConnectionError("secret-uri-should-not-leak")),
    ):
        with pytest.raises(RuntimeError, match="Tidak dapat terhubung ke MongoDB"):
            await initialize_mongodb()


@pytest.mark.asyncio
async def test_bootstrap_partial_data_without_marker_runs_upsert_without_deleting():
    db, meta_coll, vendors_coll = _make_fake_db(vendor_count=15, seed_marker=None)
    vendors_coll.count_documents = AsyncMock(side_effect=[15, 120, 120])
    seed_calls = []

    with (
        patch("app.database.bootstrap.connect_mongodb", new=AsyncMock(return_value=db)),
        patch("app.database.bootstrap.ensure_all_indexes", new=AsyncMock(return_value={})),
        patch("app.database.bootstrap.ensure_vendors_vector_index", new=AsyncMock(return_value="exists")),
    ):
        result = await initialize_mongodb(seed_runner=lambda: seed_calls.append(1))

    assert len(seed_calls) == 1
    assert result["seeded"] is True
    assert result["vendor_count"] == 120
    meta_coll.replace_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_bootstrap_fails_when_vector_index_not_ready():
    marker = {"_id": SEED_STATUS_DOC_ID, "status": "completed", "vendor_count": 120}
    db, _, _ = _make_fake_db(
        vendor_count=120,
        seed_marker=marker,
        vector_index_docs=[{"name": "vendor_vector_index", "status": "BUILDING", "queryable": False}],
    )

    with (
        patch("app.database.bootstrap.connect_mongodb", new=AsyncMock(return_value=db)),
        patch("app.database.bootstrap.ensure_all_indexes", new=AsyncMock(return_value={})),
        patch("app.database.bootstrap.ensure_vendors_vector_index", new=AsyncMock(return_value="exists")),
    ):
        with pytest.raises(RuntimeError, match="belum siap"):
            await initialize_mongodb(
                vector_ready_timeout_sec=0.05,
                vector_poll_interval_sec=0.01,
            )
