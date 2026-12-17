# 03 — LangGraph Workflow Specification

Workflow rekomendasi diimplementasikan sebagai `StateGraph` pada LangGraph. Setiap node memiliki tanggung jawab tunggal: membaca `ProcurementState`, menjalankan service/agent, dan mengembalikan pembaruan state parsial.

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
    final_response: dict[str, Any]
    errors: list[dict[str, Any]]
    execution_trace: list[dict[str, Any]]
```

---

## 2. Daftar Node & Tanggung Jawab

| No. | Node | File Target | Tanggung Jawab | Sifat |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `validate_request` | `nodes/validation.py` | Validasi `UserRequestSchema` & inisialisasi trace | Deterministik (Pydantic) |
| 2 | `retrieve_internal_vendors` | `nodes/retrieval.py` | **MongoDB Atlas `$vectorSearch`** pada `vendors.embedding` + filter jarak `user_location` | Vector + Async Mongo |
| 3 | `normalize_candidates` | `nodes/retrieval.py` | Menyamakan ke `VendorSchema` & deduplikasi (`vendor_id`/`place_id`) | Deterministik (Python) |
| 4 | `curate_vendors` | `nodes/curation.py` | Menjalankan Model 1 pada kandidat yang belum dievaluasi | Deterministik (Joblib ML) |
| 5 | `discover_external_vendors` | `nodes/discovery.py` | Google Maps/Places fallback jika vendor `VALID` masih kurang | Eksternal API |
| 6 | `rank_vendors` | `nodes/ranking.py` | Menjalankan Model 2 + preferensi bobot user pada `valid_vendors` | Deterministik (Python/Joblib) |
| 7 | `freeze_recommendations` | `nodes/ranking.py` | Memilih maksimal `top_k` ($\le 3$) dan mengunci `rank` + `score` | Deterministik (Python) |
| 8 | `enrich_stage_a` | `nodes/enrichment.py` | Menjalankan **Business** (+ district resolve) & **Product** enrichment paralel per vendor | Async Concurrency + LangChain/LLM |
| 9 | `enrich_stage_b_shipping` | `nodes/enrichment.py` | Menjalankan **Shipping** enrichment paralel jika input lengkap (`district`, `weight`, `item_value`) | Deterministik (`shipping_service`) |
| 10 | `validate_enrichment` | `nodes/enrichment.py` | Validasi Pydantic enrichment, provenance, dan `validate_ranking_invariant` | Deterministik (Pydantic/Python) |
| 11 | `synthesize_response` | `nodes/synthesis.py` | Memanggil LLM (OpenRouter) untuk menyusun `RecommendationExplanation` | LangChain + OpenRouter |
| 12 | `build_response` | `nodes/response.py` | Menyusun `RecommendationResponseSchema`, tentukan status (`success` / `partial_success` / `no_recommendation`), simpan ke `recommendation_logs` | Deterministik (Pydantic + Mongo) |

---

## 3. Diagram Alur Workflow (Mermaid)

```mermaid
flowchart TD
    A["validate_request"] --> B["retrieve_internal_vendors (Atlas Vector Search)"]
    B --> C["normalize_candidates (13-col Schema)"]
    C --> D["curate_vendors (Model 1)"]
    D --> E{"Check Valid Vendors"}

    E -- "VALID < target & fallback belum jalan" --> F["discover_external_vendors (Google Places)"]
    F --> C

    E -- "VALID == 0 & fallback sudah jalan" --> Z1["build_response (no_recommendation)"]
    E -- "VALID >= 1 (cukup / fallback sudah jalan)" --> G["rank_vendors (Model 2 CBF)"]

    G --> H["freeze_recommendations (Top <= 3)"]
    H --> I["enrich_stage_a (Parallel: Business + Product)"]
    I --> J["enrich_stage_b_shipping (Parallel: Shipping if complete)"]
    J --> K["validate_enrichment + Invariant Check"]
    K --> L["synthesize_response (LLM OpenRouter)"]
    L --> Z2["build_response (success / partial_success)"]
```

---

## 4. Aturan *Conditional Edges* (`app/graph/edges.py`)

### 4.1 Percabangan Pasca-Kurasi (*Post-Curation Sufficiency*)
Evaluasi kecukupan kandidat **dilakukan setelah Model 1** (bukan hanya menghitung dokumen mentah MongoDB), dengan aturan:
1. Hitung `valid_count = len(valid_vendors)`.
2. Target minimum adalah `target = request["top_k"]` (maksimal `3`).
3. Jika `valid_count < target` **dan** `not state.get("fallback_executed", False)`:
   - Arahkan ke `discover_external_vendors`, set `fallback_executed = True`.
   - Kandidat eksternal masuk kembali ke `normalize_candidates` (dengan deduplikasi terhadap `internal_candidates`), lalu hanya kandidat baru yang dievaluasi ulang di `curate_vendors`.
4. Jika `valid_count == 0` **dan** `fallback_executed == True`:
   - Arahkan langsung ke `build_response` dengan status `no_recommendation`.
5. Selain itu (`valid_count >= 1`):
   - Arahkan ke `rank_vendors` (jika tersedia 1 atau 2 vendor valid, tetap rekomendasikan sesuai jumlah yang tersedia).

### 4.2 Percabangan & Isolasi pada *Staged Enrichment*
- **Stage A (`enrich_stage_a`)**: Menjalankan `business_enrichment` dan `product_enrichment` untuk masing-masing vendor (maksimal 3 vendor $\times$ 2 task = 6 task) di bawah `asyncio.Semaphore` dan timeout per task.
- **Stage B (`enrich_stage_b_shipping`)**: Berjalan setelah Stage A selesai agar bisa memanfaatkan `district_code` hasil Business/Geolocation dan `unit_price` / `weight_per_unit_gram` hasil Product Enrichment. Setiap vendor dievaluasi independen: kegagalan atau `skipped` pada satu vendor tidak memengaruhi vendor lain.
- **Error Handling:** Jika terjadi error pada node non-kritis (mis. `synthesize_response` gagal karena kuota Gemini habis), node mencatat ke `errors` dan `build_response` tetap mengembalikan rekomendasi ter-ranking beserta fallback explanation deterministik dengan status `partial_success`.
