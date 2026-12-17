"""Koleksi dan indeks MongoDB sesuai docs/01-data-contracts-and-mongodb.md.

Modul ini menjadi satu-satunya sumber daftar koleksi dan indeks agar
``ensure_all_indexes`` (CLI/startup) dan test selalu selaras dengan kontrak.
Atlas Vector Search Index tidak dapat dibuat lewat ``create_indexes`` biasa,
sehingga ditangani terpisah oleh ``ensure_vendors_vector_index`` (dipakai
scripts/seed_mongodb_vectors.py).
"""

from typing import Any

from pymongo import ASCENDING, DESCENDING, GEOSPHERE
from pymongo.operations import SearchIndexModel
from pymongo.errors import OperationFailure

# ---------------------------------------------------------------------------
# Nama koleksi
# ---------------------------------------------------------------------------
VENDORS = "vendors"
VENDOR_PRODUCTS = "vendor_products"
VENDOR_CURATION = "vendor_curation"
VENDOR_ENRICHMENT = "vendor_enrichment"
SHIPPING_QUOTES = "shipping_quotes"
RECOMMENDATION_LOGS = "recommendation_logs"
MODEL_REGISTRY = "model_registry"

COLLECTIONS: tuple[str, ...] = (
    VENDORS,
    VENDOR_PRODUCTS,
    VENDOR_CURATION,
    VENDOR_ENRICHMENT,
    SHIPPING_QUOTES,
    RECOMMENDATION_LOGS,
    MODEL_REGISTRY,
)

VECTOR_INDEX_NAME = "vendor_vector_index"

# ---------------------------------------------------------------------------
# Spesifikasi indeks per koleksi (format netral agar mudah diuji).
# Setiap entri: {"keys": [(field, arah), ...], "options": {...}}.
# ---------------------------------------------------------------------------
INDEX_SPECS: dict[str, list[dict[str, Any]]] = {
    VENDORS: [
        {
            "keys": [("id", ASCENDING)],
            "options": {"name": "idx_vendor_id_unique", "unique": True},
        },
        {
            "keys": [("place_id", ASCENDING)],
            "options": {
                "name": "idx_place_id_sparse_unique",
                "unique": True,
                "sparse": True,
            },
        },
        {
            "keys": [("location.geo", GEOSPHERE)],
            "options": {"name": "idx_location_2dsphere"},
        },
        {
            "keys": [("keyword", ASCENDING)],
            "options": {"name": "idx_keyword"},
        },
    ],
    VENDOR_PRODUCTS: [
        {
            "keys": [("vendor_id", ASCENDING), ("category", ASCENDING)],
            "options": {"name": "idx_vendor_product_vendor_category"},
        },
        {
            "keys": [("updated_at", ASCENDING)],
            "options": {"name": "idx_vendor_product_updated_at"},
        },
    ],
    VENDOR_CURATION: [
        {
            "keys": [("vendor_id", ASCENDING), ("category", ASCENDING)],
            "options": {
                "name": "idx_curation_vendor_category_unique",
                "unique": True,
            },
        },
        {
            "keys": [("status", ASCENDING)],
            "options": {"name": "idx_curation_status"},
        },
    ],
    VENDOR_ENRICHMENT: [
        {
            "keys": [("vendor_id", ASCENDING)],
            "options": {"name": "idx_enrichment_vendor_id"},
        },
        {
            "keys": [("expires_at", ASCENDING)],
            "options": {
                "name": "idx_enrichment_expires_ttl",
                "expireAfterSeconds": 0,
            },
        },
    ],
    SHIPPING_QUOTES: [
        {
            "keys": [("idempotency_key", ASCENDING)],
            "options": {
                "name": "idx_shipping_idempotency_unique",
                "unique": True,
            },
        },
        {
            "keys": [("quoted_at", ASCENDING)],
            "options": {"name": "idx_shipping_quoted_at"},
        },
    ],
    RECOMMENDATION_LOGS: [
        {
            "keys": [("request_id", ASCENDING)],
            "options": {"name": "idx_log_request_id_unique", "unique": True},
        },
        {
            "keys": [("created_at", DESCENDING)],
            "options": {"name": "idx_log_created_at"},
        },
    ],
    MODEL_REGISTRY: [
        {
            "keys": [("model_name", ASCENDING), ("version", ASCENDING)],
            "options": {
                "name": "idx_model_name_version_unique",
                "unique": True,
            },
        },
        {
            "keys": [("is_active", ASCENDING)],
            "options": {"name": "idx_model_is_active"},
        },
    ],
}


def vector_index_model(vector_dimensions: int) -> SearchIndexModel:
    """Definisi Atlas Vector Search Index pada ``vendors.embedding``."""
    return SearchIndexModel(
        definition={
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": vector_dimensions,
                    "similarity": "cosine",
                },
                {"type": "filter", "path": "keyword"},
                {"type": "filter", "path": "source"},
            ]
        },
        name=VECTOR_INDEX_NAME,
        type="vectorSearch",
    )


async def ensure_all_indexes(db: Any) -> dict[str, list[str]]:
    """Buat semua koleksi (implisit) dan indeksnya secara idempoten.

    Mengembalikan peta ``nama_koleksi -> daftar nama indeks`` yang dibuat.
    """
    created: dict[str, list[str]] = {}
    for collection_name in COLLECTIONS:
        collection = db[collection_name]
        names: list[str] = []
        for spec in INDEX_SPECS[collection_name]:
            name = await collection.create_index(spec["keys"], **spec["options"])
            names.append(name)
        created[collection_name] = names
    return created


async def ensure_vendors_vector_index(collection: Any, vector_dimensions: int) -> str:
    """Buat Atlas Vector Search Index ``vendor_vector_index`` bila belum ada.

    Mengembalikan status: ``"exists"``, ``"created"``, atau ``"unsupported"``
    (mis. cluster lokal/emulator yang tidak mendukung Search Index).
    """
    candidates = await collection.list_search_indexes(name=VECTOR_INDEX_NAME)
    existing = await candidates.to_list(length=1)
    if existing:
        return "exists"
    try:
        await collection.create_search_index(model=vector_index_model(vector_dimensions))
        return "created"
    except OperationFailure:
        return "unsupported"
