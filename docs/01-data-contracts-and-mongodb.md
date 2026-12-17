# 01 — Data Contracts & MongoDB Design

Seluruh modul backend, ML pipeline, LangGraph nodes, dan frontend harus mengikuti kontrak Pydantic v2 dan skema MongoDB berikut secara konsisten.

---

## 1. Enum & Status Standar

```python
from enum import Enum

class CurationStatus(str, Enum):
    VALID = "VALID"
    INVALID = "INVALID"
    UNCERTAIN = "UNCERTAIN"

class ProductMatchStatus(str, Enum):
    MATCHED = "matched"
    PARTIALLY_MATCHED = "partially_matched"
    NOT_MATCHED = "not_matched"
    NOT_FOUND = "not_found"

class EnrichmentTaskStatus(str, Enum):
    SUCCESS = "success"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"

class ShippingStatus(str, Enum):
    AVAILABLE = "available"
    SKIPPED = "skipped"
    NOT_REQUESTED = "not_requested"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"

class ApiResponseStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    NO_RECOMMENDATION = "no_recommendation"
    VALIDATION_ERROR = "validation_error"
    PROCESSING_ERROR = "processing_error"
```

---

## 2. Pydantic Contracts (`app/schemas/`)

### 2.1 `UserRequestSchema` (`app/schemas/request.py`)

Koordinat pengguna berasal dari **lokasi device user** (Browser Geolocation API / input koordinat frontend).

```python
from typing import Optional
from pydantic import BaseModel, Field, model_validator

class LocationInput(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    address_text: Optional[str] = None
    district_name: Optional[str] = None
    district_code: Optional[str] = None  # Opsional; di-resolve jika kosong

class RankingWeights(BaseModel):
    distance: float = Field(default=0.40, ge=0.0, le=1.0)
    rating: float = Field(default=0.30, ge=0.0, le=1.0)
    review_count: float = Field(default=0.30, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_sum_equals_one(self) -> "RankingWeights":
        total = round(self.distance + self.rating + self.review_count, 6)
        if abs(total - 1.0) > 1e-4:
            raise ValueError("Total bobot ranking (distance + rating + review_count) harus sama dengan 1.0")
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
```

> **Catatan kontrak:**
> - `item_value_idr` bersifat **opsional**. Jika tidak diisi user, backend menghitung $P_{\text{unit}} \times Q$ dari harga produk terverifikasi hasil *Product Enrichment*. Jika harga tidak ditemukan dan provider shipment mewajibkannya, status shipment menjadi `skipped` (`ITEM_VALUE_NOT_AVAILABLE`).
> - User dapat mengisi `weight_per_unit_gram` **atau** `total_weight_gram` (satuan gram). Jika `total_weight_gram` diisi langsung oleh user, nilai tersebut diprioritaskan; jika tidak, dihitung `weight_per_unit_gram * product.quantity`.

### 2.2 `VendorSchema` (`app/schemas/vendor.py`) — Selaras 13 Kolom Dataset

Skema vendor menyimpan **13 kolom standar dataset** (`handuk_sarung_kardus_combine_clean.xlsx`) ditambah metadata lokasi GeoJSON & vector search agar kandidat dari MongoDB maupun Google Maps fallback dapat langsung diproses seragam oleh Model 1 & Model 2 (`vendor_cbf_artifact.joblib`):

```python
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
    jarak: Optional[float] = Field(default=None, ge=0.0)  # km dari user_location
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
```

### 2.3 `EnrichmentSchema` & `ProductExtractionSchema` (`app/schemas/product.py` & `enrichment.py`)

```python
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

class ProvenanceRecord(BaseModel):
    source_type: str  # "google_places", "vendor_website", "nominatim", "internal_db"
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
    stock_status: Optional[str] = None  # "in_stock", "out_of_stock", "unknown"
    missing_fields: list[str] = Field(default_factory=list)
    provenance: Optional[ProvenanceRecord] = None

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
```

### 2.4 `ShippingRequestSchema` & `ShippingResponseSchema` (`app/schemas/shipping.py`)

Selaras dengan kontrak provider **`api.co.id` Courier v2 Rates** (`GET https://use.api.co.id/courier/v2/rates`):

```python
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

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
    origin_district_code: str  # Format 6 digit kode kecamatan, mis. "317404"
    destination_district_code: str  # Format 6 digit kode kecamatan, mis. "327301"
    weight_kg: float = Field(..., gt=0.0)  # Dikonversi dari total_weight_gram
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
```

### 2.5 `RecommendationResponseSchema` (`app/schemas/response.py`)

```python
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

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
    metadata: dict = Field(default_factory=dict)
    created_at: datetime
```

---

## 3. Desain Koleksi & Indeks MongoDB

Gunakan **async MongoDB driver** (`AsyncMongoClient` pada `pymongo >= 4.9` atau `motor`) dan pisahkan koleksi berdasarkan siklus hidup & masa berlaku data.

| Koleksi | Isi Utama | Indeks Wajib |
| :--- | :--- | :--- |
| `vendors` | 13 kolom standar dataset, `place_id`, `location.geo`, `embedding_text`, `embedding` (vector) | `id` (unique), `place_id` (sparse unique), `location.geo` (`2dsphere`), `keyword`, Atlas Vector Search Index (`vendor_vector_index` pada `embedding`, `cosine`) |
| `vendor_products` | Katalog produk internal, spesifikasi, harga, satuan | `(vendor_id, category)`, `updated_at` |
| `vendor_curation` | Hasil evaluasi Model 1 per `(vendor_id, category)` | `(vendor_id, category)` (unique), `status` |
| `vendor_enrichment` | Cache hasil Google Places & website/product enrichment | `vendor_id`, `expires_at` (TTL optional) |
| `shipping_quotes` | Quote tarif ongkos kirim bertanggal & `idempotency_key` | `idempotency_key` (unique), `quoted_at` |
| `recommendation_logs` | Request, status async job, ranking final, trace eksekusi, response | `request_id` (unique), `created_at` |
| `model_registry` | Versi artefak `.joblib`, parameter smoothing, metadata | `(model_name, version)` (unique), `is_active` |

> **Peringatan GeoJSON:** Indeks `2dsphere` mewajibkan `coordinates: [longitude, latitude]`. Jangan pernah menyimpan `[latitude, longitude]` karena query `$geoNear` akan gagal atau menghitung jarak salah.

---

## 4. Kebijakan Masa Berlaku (*Data Freshness*)

| Jenis Data | Perlakuan & Aturan Penyajian |
| :--- | :--- |
| Identitas & alamat vendor | Simpan permanen; perbarui jika ada perbedaan dari Places Details |
| Koordinat & `district_code` | Simpan beserta sumber pemetaan (`mapping_source`) & tanggal verifikasi |
| Rating & `review_count` | Cache wajar (mis. TTL 7 hari) |
| Harga produk | Selalu lampirkan `retrieved_at`; jangan sajikan harga lama sebagai harga real-time |
| Stok produk | Cepat berubah; gunakan status `unknown` jika tidak ada keterangan eksplisit |
| Tarif shipment | Simpan sebagai quote bertanggal di `shipping_quotes` (TTL pendek, mis. 24 jam), bukan atribut permanen vendor |
