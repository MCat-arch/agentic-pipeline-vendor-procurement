"""Kontrak input/output service kurasi Model 1."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.enums import CurationStatus


class CurationFeatureInput(BaseModel):
    """Fitur mentah yang dibutuhkan Model 1 (boleh sebagian kosong).

    Model 1 adalah pipeline teks TF-IDF; teks dibentuk dari tiga atribut ini.
    Kandidat Google Places dapat mengirim ``None`` untuk atribut yang tidak
    tersedia, dan pipeline akan memakai nilai ``unknown``.
    """

    keyword: Optional[str] = None
    tipe_toko: Optional[str] = None
    nama_toko: Optional[str] = None
    source: Literal["internal_db", "google_places"] = "internal_db"
    business_status: Optional[str] = None
    types: list[str] = Field(default_factory=list)


class CurationResult(BaseModel):
    """Output inferensi Model 1 sesuai kontrak docs/02."""

    vendor_id: str
    category: str
    status: CurationStatus
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    model_version: str
    evaluated_at: datetime
