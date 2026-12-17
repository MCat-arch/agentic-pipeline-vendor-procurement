from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field

from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.enums import ApiResponseStatus, CurationStatus
from app.schemas.product import ProductExtractionSchema
from app.schemas.shipping import ShippingResponseSchema
from app.schemas.vendor import VendorSchema


class RankedVendorOutput(BaseModel):
    vendor_id: str
    rank: int = Field(..., ge=1, le=3)
    ranking_score: float
    curation_status: CurationStatus
    vendor: VendorSchema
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
