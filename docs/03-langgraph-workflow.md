# 03 — LangGraph Workflow Specification

Workflow rekomendasi diimplementasikan sebagai dua `StateGraph` LangGraph terpisah pada `app/graph/builder.py`:

- **Main Recommendation Graph** (`build_graph`): flow utama `POST /api/v1/recommendations`, kandidat hanya dari MongoDB Atlas internal (`$vectorSearch`), tanpa fallback otomatis, `top_k=1`.
- **AI Discovery Graph** (`build_discovery_graph`): flow `POST /api/v1/ai-discovery`, kandidat hanya dari Google Places API (`discover_external_vendors`), full pipeline, default/maks `top_k=3`, tanpa auto-save ke koleksi `vendors`.

Setiap node memiliki tanggung jawab tunggal: membaca `ProcurementState`, menjalankan service/agent, dan mengembalikan pembaruan state parsial. Kedua graph memakai ulang node kurasi, ranking, enrichment, synthesis, dan response yang sama.

---

## 1. Definisi `ProcurementState` (`app/graph/state.py`)

State hanya menyimpan data operasional yang diperlukan antar-node dan referensi/ringkasan—**jangan** menyimpan HTML mentah halaman web atau payload besar lainnya di state (simpan HTML/raw log di storage/MongoDB jika perlu audit).

```python
from typing import Any, TypedDict

class ProcurementState(TypedDict, total=False):
    # Request & tracking
    request_id: str
    request: dict[str, Any]

    # Retrieval & Discovery
    internal_candidates: list[dict[str, Any]]
    external_candidates: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    fallback_executed: bool
    retrieval_metadata: dict[str, Any]

    # Curation (Model 1)
    curated_vendors: list[dict[str, Any]]
    valid_vendors: list[dict[str, Any]]
    curation_metadata: dict[str, Any]

    # Ranking (Model 2) — dikunci di freeze_recommendations
    ranked_vendors: list[dict[str, Any]]
    selected_vendors: list[dict[str, Any]]
    ranking_metadata: dict[str, Any]

    # Enrichment (Stage A: Business + Product, Stage B: Shipping)
    business_enrichment_results: dict[str, dict[str, Any]]
    product_enrichment_results: dict[str, dict[str, Any]]
    shipping_results: dict[str, dict[str, Any]]
    enrichment_metadata: dict[str, Any]

    # Output & Observability
    explanation: dict[str, Any]
    review_summaries: dict[str, str]
    final_response: dict[str, Any]
    errors: list[dict[str, Any]]
    execution_trace: list[dict[str, Any]]
    synthesis_metadata: dict[str, Any]
```

---

## 2. Daftar Node & Tanggung Jawab

| No. | Node | File Target | Tanggung Jawab | Sifat |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `validate_request` | `nodes/validation.py` | Validasi `UserRequestSchema` & inisialisasi trace | Deterministik (Pydantic) |
| 2 | `retrieve_internal_vendors` | `nodes/retrieval.py` | **MongoDB Atlas `$vectorSearch`** pada `vendors.embedding` + filter jarak `user_location` (hanya Main Graph) | Vector + Async Mongo |
| 3 | `normalize_candidates` | `nodes/retrieval.py` | Menyamakan ke `VendorSchema` & deduplikasi (`vendor_id`/`place_id`) | Deterministik (Python) |
| 4 | `curate_vendors` | `nodes/curation.py` | Menjalankan Model 1 pada kandidat yang belum dievaluasi | Deterministik (Joblib ML) |
| 5 | `discover_external_vendors` | `nodes/discovery.py` | Google Places API discovery di awal AI Discovery Graph (`needed = top_k`) | Eksternal API |
| 6 | `rank_vendors` | `nodes/ranking.py` | Menjalankan Model 2 + preferensi bobot user pada `valid_vendors` | Deterministik (Python/Joblib) |
| 7 | `freeze_recommendations` | `nodes/ranking.py` | Memilih maksimal `top_k` ($\le 3$) dan mengunci `rank` + `score` | Deterministik (Python) |
| 8 | `enrich_stage_a` | `nodes/enrichment.py` | Menjalankan **Business** (+ district resolve) & **Product** enrichment paralel per vendor | Async Concurrency + LangChain/LLM |
| 9 | `enrich_stage_b_shipping` | `nodes/enrichment.py` | Menjalankan **Shipping** enrichment paralel jika input lengkap (`district`, `weight`, `item_value`) | Deterministik (`shipping_service`) |
| 10 | `validate_enrichment` | `nodes/enrichment.py` | Validasi Pydantic enrichment, provenance, dan `validate_ranking_invariant` | Deterministik (Pydantic/Python) |
| 11 | `synthesize_response` | `nodes/synthesis.py` | Memanggil LLM (OpenRouter) untuk menyusun `RecommendationExplanation` | LangChain + OpenRouter |
| 12 | `build_response` | `nodes/response.py` | Menyusun `RecommendationResponseSchema`, tentukan status (`success` / `partial_success` / `no_recommendation`); penulisan log dimiliki `RecommendationService` | Deterministik (Pydantic) |

---

## 3. Diagram Alur Workflow (Mermaid)

### 3.1 Flow Utama — Internal Only (`POST /api/v1/recommendations`, `top_k = 1`)

```mermaid
flowchart TD
    A["validate_request (top_k forced = 1 oleh route)"] --> B["retrieve_internal_vendors (Atlas Vector Search)"]
    B --> C["normalize_candidates (13-col Schema)"]
    C --> D["curate_vendors (Model 1)"]
    D --> E{"Check Valid Vendors"}

    E -- "VALID == 0" --> Z1["build_response (no_recommendation)"]
    E -- "VALID >= 1" --> G["rank_vendors (Model 2 CBF)"]

    G --> H["freeze_recommendations (Top 1)"]
    H --> I["enrich_stage_a (Parallel: Business + Product)"]
    I --> J["enrich_stage_b_shipping (Parallel: Shipping if complete)"]
    J --> K["validate_enrichment + Invariant Check"]
    K --> L["synthesize_response (LLM OpenRouter)"]
    L --> Z2["build_response (success / partial_success)"]
```

Tidak ada fallback otomatis ke Google Places: jika vendor `VALID` kurang dari target atau `0`, flow mengembalikan apa adanya (ranking seadanya atau `no_recommendation`).

### 3.2 Flow Baru — AI Discovery Eksternal (`POST /api/v1/ai-discovery`, `top_k <= 3`, No Auto-Save)

```mermaid
flowchart TD
    A["validate_request (default top_k=3, max 3)"] --> B["discover_external_vendors (Google Places)"]
    B --> C["normalize_candidates (13-col Schema + max 10 latest reviews)"]
    C --> D["curate_vendors (Model 1)"]
    D --> E{"Check Valid Vendors"}

    E -- "VALID == 0" --> Z1["build_response (no_recommendation)"]
    E -- "VALID >= 1" --> G["rank_vendors (Model 2 CBF)"]

    G --> H["freeze_recommendations (Top <= 3)"]
    H --> I["enrich_stage_a (Parallel: Business + Product)"]
    I --> J["enrich_stage_b_shipping (Parallel: Shipping if complete)"]
    J --> K["validate_enrichment + Invariant Check"]
    K --> L["synthesize_response (LLM OpenRouter)"]
    L --> Z2["build_response (AiDiscoveryResponse + vendor_record)"]
```

Flow ini tidak pernah memanggil `retrieve_internal_vendors` dan tidak menulis ke koleksi `vendors`; backend utama yang melakukan CRUD saat pengguna menambahkan vendor dari UI.

---

## 4. Aturan *Conditional Edges* (`app/graph/edges.py`)

### 4.1 Percabangan Pasca-Kurasi (*Post-Curation*)
Berlaku sama untuk kedua graph:

1. `processing_error` pada state -> `build_response`.
2. Hitung `valid_count = len(valid_vendors)`.
3. Jika `valid_count == 0` -> langsung `build_response` dengan status `no_recommendation`.
4. Selain itu (`valid_count >= 1`) -> `rank_vendors` (jika tersedia 1 atau 2 vendor valid, tetap rekomendasikan sesuai jumlah yang tersedia).

Tidak ada cabang `discover_external_vendors` dari `route_after_curation`.

### 4.2 Validasi
- Main Graph: `validation_error` -> `build_response`; selain itu -> `retrieve_internal_vendors`.
- AI Discovery Graph: `validation_error` -> `build_response`; selain itu -> `discover_external_vendors`.

### 4.3 `discover_external_vendors` pada AI Discovery Graph
- Dipanggil langsung di awal flow saat `valid_vendors` kosong, sehingga `needed = top_k`.
- Provider belum dikonfigurasi atau gagal tidak menjatuhkan graph: state mencatat `provider_not_configured` / `discovery_failed`, `external_candidates = []`, lalu graph berlanjut ke `normalize_candidates` -> `curate_vendors` -> `build_response` (`no_recommendation`).

### 4.4 Percabangan & Isolasi pada *Staged Enrichment*
- **Stage A (`enrich_stage_a`)**: Menjalankan `business_enrichment` dan `product_enrichment` untuk masing-masing vendor (maksimal 3 vendor $\times$ 2 task = 6 task) di bawah `asyncio.Semaphore` dan timeout per task.
- **Stage B (`enrich_stage_b_shipping`)**: Berjalan setelah Stage A selesai agar bisa memanfaatkan `district_code` hasil Business/Geolocation dan `unit_price` / `weight_per_unit_gram` hasil Product Enrichment. Setiap vendor dievaluasi independen: kegagalan atau `skipped` pada satu vendor tidak memengaruhi vendor lain.
- **Error Handling:** Jika terjadi error pada node non-kritis (mis. `synthesize_response` gagal karena kuota Gemini habis), node mencatat ke `errors` dan `build_response` tetap mengembalikan rekomendasi ter-ranking beserta fallback explanation deterministik dengan status `partial_success`.
