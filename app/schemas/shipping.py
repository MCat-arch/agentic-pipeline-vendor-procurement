from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

from app.schemas.enums import ShippingStatus


class ShippingRateOption(BaseModel):
    courier_code: str
    courier_name: str
    service_code: str
    service_name: str
    etd: Optional[str] = None
    is_cheapest: bool = False
    is_fastest: bool = False
    price: float = Field(..., ge=0.0)
    handling_fee: float = Field(default=0.0, ge=0.0)
    total_price: float = Field(..., ge=0.0)


class ShippingRequestSchema(BaseModel):
    vendor_id: str
    origin_district_code: str
    destination_district_code: str
    weight_kg: float = Field(..., gt=0.0)
    item_value: float = Field(..., ge=0.0)
    insurance: bool = False
    idempotency_key: str


class ShippingResponseSchema(BaseModel):
    status: ShippingStatus
    quote_id: Optional[str] = None
    reason: Optional[str] = None
    rates: list[ShippingRateOption] = Field(default_factory=list)
    provider: Optional[str] = "api_co_id"
    quoted_at: Optional[datetime] = None
