"""Fixture test: bungkus mongomock (sync) menjadi antarmuka mirip AsyncDatabase."""

import mongomock
import pytest

from app.config import Settings
from app.main import create_app

TEST_SERVICE_TOKEN = "test-service-token-0123456789abcdef"


class AsyncCursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def sort(self, *args, **kwargs):
        self._cursor = self._cursor.sort(*args, **kwargs)
        return self

    def limit(self, *args, **kwargs):
        self._cursor = self._cursor.limit(*args, **kwargs)
        return self

    async def to_list(self, length=None):
        if length is not None:
            return list(self._cursor.limit(length))
        return list(self._cursor)


class AsyncCollection:
    def __init__(self, collection):
        self._c = collection

    def find(self, *args, **kwargs):
        return AsyncCursor(self._c.find(*args, **kwargs))

    def aggregate(self, pipeline):
        return AsyncCursor(self._c.aggregate(pipeline))

    async def find_one(self, *args, **kwargs):
        return self._c.find_one(*args, **kwargs)

    async def insert_one(self, *args, **kwargs):
        return self._c.insert_one(*args, **kwargs)

    async def insert_many(self, *args, **kwargs):
        return self._c.insert_many(*args, **kwargs)

    async def update_one(self, *args, **kwargs):
        return self._c.update_one(*args, **kwargs)

    async def update_many(self, *args, **kwargs):
        return self._c.update_many(*args, **kwargs)

    async def replace_one(self, *args, **kwargs):
        return self._c.replace_one(*args, **kwargs)

    async def delete_one(self, *args, **kwargs):
        return self._c.delete_one(*args, **kwargs)

    async def delete_many(self, *args, **kwargs):
        return self._c.delete_many(*args, **kwargs)

    async def count_documents(self, *args, **kwargs):
        return self._c.count_documents(*args, **kwargs)

    async def create_index(self, *args, **kwargs):
        return self._c.create_index(*args, **kwargs)

    async def create_indexes(self, *args, **kwargs):
        return self._c.create_indexes(*args, **kwargs)

    async def index_information(self, *args, **kwargs):
        return self._c.index_information(*args, **kwargs)


class AsyncDatabase:
    def __init__(self, db):
        self._db = db

    def __getitem__(self, name):
        return AsyncCollection(self._db[name])

    async def list_collection_names(self):
        return self._db.list_collection_names()


@pytest.fixture
def mock_db():
    """Database in-memory baru untuk setiap test."""
    return AsyncDatabase(mongomock.MongoClient().fresh_db)


@pytest.fixture
def raw_db():
    """Database mongomock sync asli, untuk memeriksa isi dokumen langsung."""
    return mongomock.MongoClient().fresh_db


@pytest.fixture
def api_settings():
    """Konfigurasi test deterministik, tidak membaca .env lokal."""
    return Settings(
        _env_file=None,
        app_env="test",
        orchestrator_service_token=TEST_SERVICE_TOKEN,
        enable_legacy_routes=False,
        expose_api_docs=False,
    )


@pytest.fixture
def api_app(api_settings):
    return create_app(api_settings)


@pytest.fixture
def auth_headers():
    return {"Authorization": f"Bearer {TEST_SERVICE_TOKEN}"}
