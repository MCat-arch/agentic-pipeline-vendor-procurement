from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class GeoPoint(BaseModel):
    type: Literal["Point"] = "Point"
    # WAJIB urutan [longitude, latitude] sesuai spesifikasi MongoDB GeoJSON 2dsphere
    coordinates: list[float] = Field(..., min_length=2, max_length=2)


class VendorLocation(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    geo: GeoPoint
    address: Optional[str] = None
    city: Optional[str] = None
    district_name: Optional[str] = None
    district_code: Optional[str] = None
    district_mapping_source: Optional[str] = None


class VendorSchema(BaseModel):
    # 13 Kolom Standar Dataset (internal & normalized Google Maps fallback)
    id: str
    keyword: str
    nama_toko: str
    tipe_toko: Optional[str] = None
    keakuratan: Optional[float] = None
    jarak: Optional[float] = Field(default=None, ge=0.0)
    review: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    review_count: Optional[int] = Field(default=None, ge=0)
    review_user: list[dict[str, Any]] | str | None = None
    jam_buka: Optional[str] = None
    website: Optional[str] = None
    telephone: Optional[str] = None
    link_gmaps: Optional[str] = None

    # Metadata Sistem, Geospasial & Vector Retrieval
    place_id: Optional[str] = None
    source: Literal["internal_db", "google_places"]
    location: VendorLocation
    vector_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    updated_at: Optional[datetime] = None
    # Metadata kandidat Google Places untuk aturan pre-kurasi external-rule-v1.
    business_status: Optional[str] = None
    types: list[str] = Field(default_factory=list)
