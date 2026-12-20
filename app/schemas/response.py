from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.enums import ApiResponseStatus, CurationStatus
from app.schemas.product import ProductExtractionSchema
from app.schemas.shipping import ShippingResponseSchema
from app.schemas.vendor import GeoPoint, VendorSchema


class RankedVendorSchema(VendorSchema):
    """Vendor pada respons rekomendasi: review mentah tidak ikut dikirim.

    ``review_user`` tetap diterima saat validasi data internal, tetapi
    dieksklusi dari serialisasi API; kesimpulannya ada di ``review_summary``.
    """

    review_user: list[dict[str, Any]] | str | None = Field(default=None, exclude=True)
    review_summary: Optional[str] = None


class RankedVendorOutput(BaseModel):
    vendor_id: str
    rank: int = Field(..., ge=1, le=3)
    ranking_score: float
    curation_status: CurationStatus
    vendor: RankedVendorSchema
    business_enrichment: Optional[BusinessEnrichmentSchema] = None
    product_enrichment: Optional[ProductExtractionSchema] = None
    shipping: Optional[ShippingResponseSchema] = None


class RecommendationExplanation(BaseModel):
    summary: str
    vendor_explanations: list[str]
    limitations: list[str]


class RecommendationResponseSchema(BaseModel):
    request_id: str
    status: ApiResponseStatus
    recommendations: list[RankedVendorOutput] = Field(default_factory=list, max_length=3)
    explanation: Optional[RecommendationExplanation] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


# ---------------------------------------------------------------------------
# Skema respons publik ringkas (hanya serializer; pipeline internal tetap).
# ---------------------------------------------------------------------------


class PublicLocation(BaseModel):
    address: Optional[str] = None
    distance_km: Optional[float] = None


class PublicContact(BaseModel):
    phone: Optional[str] = None
    website: Optional[str] = None


class PublicBusiness(BaseModel):
    rating: Optional[float] = None
    review_count: Optional[int] = None
    review_summary: Optional[str] = None


class PublicProduct(BaseModel):
    match_status: Optional[str] = None
    product_name: Optional[str] = None
    price: Optional[float] = None
    weight: Optional[float] = None
    stock: Optional[str] = None


class PublicShippingOption(BaseModel):
    courier: Optional[str] = None
    service: Optional[str] = None
    total_price: float
    etd: Optional[str] = None


class PublicShipping(BaseModel):
    status: str
    cheapest_options: list[PublicShippingOption] = Field(
        default_factory=list, max_length=3
    )


class PublicVendor(BaseModel):
    vendor_id: str
    rank: int = Field(..., ge=1, le=3)
    name: Optional[str] = None
    category: Optional[str] = None
    ranking_score: float
    location: PublicLocation
    contact: PublicContact
    business: PublicBusiness
    product: PublicProduct
    shipping: PublicShipping
    reason: Optional[str] = None


class PublicSummary(BaseModel):
    total_vendors: int = 0
    recommendation: Optional[str] = None


class PublicEnrichmentMetadata(BaseModel):
    business_enrichment: Optional[str] = None
    product_enrichment: Optional[str] = None
    shipping_enrichment: Optional[str] = None


class PublicRecommendationResponse(BaseModel):
    request_id: str
    status: ApiResponseStatus
    message: str
    summary: PublicSummary
    vendors: list[PublicVendor] = Field(default_factory=list)
    metadata: PublicEnrichmentMetadata


# ---------------------------------------------------------------------------
# Skema respons AI Discovery (vendor_record siap CRUD backend utama).
# ---------------------------------------------------------------------------


class VendorRecordLocation(BaseModel):
    """Lokasi dokumen ``vendors``: koordinat + GeoJSON ``[longitude, latitude]``."""

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    geo: GeoPoint
    address: Optional[str] = None
    city: Optional[str] = None
    district_name: Optional[str] = None
    district_code: Optional[str] = None


class VendorDatabaseRecord(BaseModel):
    """13 kolom standar dataset + metadata lokasi/sumber untuk insert ``vendors``."""

    id: str
    keyword: str
    nama_toko: str
    tipe_toko: Optional[str] = None
    keakuratan: Optional[float] = None
    jarak: Optional[float] = Field(default=None, ge=0.0)
    review: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    review_count: Optional[int] = Field(default=None, ge=0)
    review_user: list[dict[str, Any]] = Field(default_factory=list, max_length=10)
    jam_buka: Optional[str] = None
    website: Optional[str] = None
    telephone: Optional[str] = None
    link_gmaps: Optional[str] = None
    place_id: Optional[str] = None
    source: Literal["internal_db", "google_places"]
    location: VendorRecordLocation


class AiDiscoveryVendor(PublicVendor):
    vendor_record: VendorDatabaseRecord


class AiDiscoveryMetadata(PublicEnrichmentMetadata):
    mode: str = "ai_discovery"


class AiDiscoveryResponse(BaseModel):
    request_id: str
    status: ApiResponseStatus
    message: str
    summary: PublicSummary
    vendors: list[AiDiscoveryVendor] = Field(default_factory=list, max_length=3)
    metadata: AiDiscoveryMetadata
