from typing import Optional
from pydantic import BaseModel, Field

from app.schemas.enums import EnrichmentTaskStatus
from app.schemas.product import ProvenanceRecord


class BusinessEnrichmentSchema(BaseModel):
    status: EnrichmentTaskStatus
    formatted_address: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    opening_hours: list[str] = Field(default_factory=list)
    business_status: Optional[str] = None
    district_code: Optional[str] = None
    district_name: Optional[str] = None
    provenance: Optional[ProvenanceRecord] = None
    error_reason: Optional[str] = None
