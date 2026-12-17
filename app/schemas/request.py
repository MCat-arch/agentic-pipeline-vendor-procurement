from typing import Optional
from pydantic import BaseModel, Field, model_validator


class LocationInput(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    address_text: Optional[str] = None
    district_name: Optional[str] = None
    district_code: Optional[str] = None


class RankingWeights(BaseModel):
    distance: float = Field(default=0.40, ge=0.0, le=1.0)
    rating: float = Field(default=0.30, ge=0.0, le=1.0)
    review_count: float = Field(default=0.30, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_sum_equals_one(self) -> "RankingWeights":
        total = round(self.distance + self.rating + self.review_count, 6)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                "Total bobot ranking (distance + rating + review_count) harus sama dengan 1.0"
            )
        return self


class ProductQuery(BaseModel):
    category: str = Field(..., min_length=1, max_length=100)
    keyword: str = Field(..., min_length=1, max_length=200)
    specifications: dict[str, str] = Field(default_factory=dict)
    quantity: int = Field(default=1, gt=0)
    unit: Optional[str] = None


class ShippingPreference(BaseModel):
    enabled: bool = True
    weight_per_unit_gram: Optional[float] = Field(default=None, gt=0)
    total_weight_gram: Optional[float] = Field(default=None, gt=0)
    item_value_idr: Optional[float] = Field(default=None, ge=0)


class UserRequestSchema(BaseModel):
    product: ProductQuery
    user_location: LocationInput
    max_distance_km: float = Field(default=25.0, gt=0.0, le=500.0)
    top_k: int = Field(default=3, ge=1, le=3)
    weights: RankingWeights = Field(default_factory=RankingWeights)
    shipping: ShippingPreference = Field(default_factory=ShippingPreference)
    language: str = Field(default="id", pattern="^(id|en)$")
