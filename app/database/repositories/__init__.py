"""Lapisan repository MongoDB async (satu-satunya pintu akses koleksi)."""

from typing import Any

from app.database.mongodb import get_database
from app.database.repositories.base import BaseRepository, utcnow
from app.database.repositories.curation_repository import CurationRepository
from app.database.repositories.enrichment_repository import EnrichmentRepository
from app.database.repositories.log_repository import RecommendationLogRepository
from app.database.repositories.model_registry_repository import ModelRegistryRepository
from app.database.repositories.product_repository import ProductRepository
from app.database.repositories.shipping_repository import ShippingRepository
from app.database.repositories.vendor_repository import (
    VendorRepository,
    build_geo_near_pipeline,
    build_vector_search_pipeline,
    vendor_doc_to_schema,
)

__all__ = [
    "BaseRepository",
    "CurationRepository",
    "EnrichmentRepository",
    "ModelRegistryRepository",
    "ProductRepository",
    "RecommendationLogRepository",
    "ShippingRepository",
    "VendorRepository",
    "build_geo_near_pipeline",
    "build_vector_search_pipeline",
    "vendor_doc_to_schema",
    "utcnow",
]


# Dependency FastAPI: pakai database aktif (lihat app.database.mongodb).
def get_vendor_repository() -> VendorRepository:
    return VendorRepository(get_database())


def get_product_repository() -> ProductRepository:
    return ProductRepository(get_database())


def get_curation_repository() -> CurationRepository:
    return CurationRepository(get_database())


def get_enrichment_repository() -> EnrichmentRepository:
    return EnrichmentRepository(get_database())


def get_shipping_repository() -> ShippingRepository:
    return ShippingRepository(get_database())


def get_log_repository() -> RecommendationLogRepository:
    return RecommendationLogRepository(get_database())


def get_model_registry_repository() -> ModelRegistryRepository:
    return ModelRegistryRepository(get_database())
