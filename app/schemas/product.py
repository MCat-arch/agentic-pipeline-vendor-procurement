from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

from app.schemas.enums import ProductMatchStatus


class ProvenanceRecord(BaseModel):
    source_type: str
    source_url: Optional[str] = None
    retrieved_at: datetime
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_snippet: Optional[str] = None


class ProductExtractionSchema(BaseModel):
    match_status: ProductMatchStatus
    matched_product_name: Optional[str] = None
    unit_price: Optional[float] = Field(default=None, ge=0.0)
    currency: Optional[str] = "IDR"
    unit: Optional[str] = None
    min_order_qty: Optional[int] = Field(default=None, ge=1)
    weight_per_unit_gram: Optional[float] = Field(default=None, gt=0.0)
    extracted_specs: dict[str, str] = Field(default_factory=dict)
    stock_status: Optional[str] = None
    missing_fields: list[str] = Field(default_factory=list)
    provenance: Optional[ProvenanceRecord] = None
