from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field

from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.enums import ApiResponseStatus, CurationStatus
from app.schemas.product import ProductExtractionSchema
from app.schemas.shipping import ShippingResponseSchema
from app.schemas.vendor import VendorSchema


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
