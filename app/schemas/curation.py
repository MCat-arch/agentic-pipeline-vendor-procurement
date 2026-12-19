"""Kontrak input/output service kurasi Model 1."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.enums import CurationStatus


class CurationFeatureInput(BaseModel):
    """Fitur mentah yang dibutuhkan Model 1 (boleh sebagian kosong).

    Model 1 adalah pipeline teks TF-IDF; teks dibentuk dari keyword, tipe toko,
    dan nama toko. Guardrail deterministik juga membaca jarak efektif
    (``jarak``) serta status buka/tutup (``status_raw``/``business_status``).
    """

    keyword: Optional[str] = None
    tipe_toko: Optional[str] = None
    nama_toko: Optional[str] = None
    source: Literal["internal_db", "google_places"] = "internal_db"
    business_status: Optional[str] = None
    types: list[str] = Field(default_factory=list)
    jarak: Optional[float] = Field(default=None, ge=0.0)
    status_raw: Optional[str] = None


class CurationResult(BaseModel):
    """Output inferensi Model 1 sesuai kontrak docs/02."""

    vendor_id: str
    category: str
    status: CurationStatus
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    keakuratan: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    alasan_evaluasi: Optional[str] = None
    matched_keyword: Optional[str] = None
    model_version: str
    evaluated_at: datetime
