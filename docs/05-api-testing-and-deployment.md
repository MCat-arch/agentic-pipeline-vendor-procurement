# 05 — FastAPI Endpoints, Testing & Deployment

Dokumen ini mencakup kontrak HTTP API, strategi testing wajib, konfigurasi deployment Hugging Face Spaces, dan tahapan implementasi.

---

## 1. Kontrak Endpoint FastAPI (`app/api/`)

Semua endpoint `/api/v1/*` wajib Bearer token `ORCHESTRATOR_SERVICE_TOKEN` dengan perbandingan constant-time. Kegagalan autentikasi seragam: HTTP `401`, body `{"detail":"Not authenticated"}`, header `WWW-Authenticate: Bearer`. Bila secret server kosong, seluruh endpoint terproteksi gagal tertutup.

| Method | Endpoint | Fungsi | Akses |
| :---: | :--- | :--- | :--- |
| `GET` | `/health` | Liveness minimal, persis `{"status":"ok"}` tanpa ping DB atau detail model | Publik |
| `POST` | `/api/v1/recommendations` | Menjalankan pipeline rekomendasi internal only (`top_k` dipaksa `1`) | Bearer token |
| `GET` | `/api/v1/recommendations/{request_id}` | Mengambil hasil rekomendasi / status proses tersimpan | Bearer token |
| `POST` | `/api/v1/ai-discovery` | Menjalankan full pipeline AI Discovery dari Google Places (`top_k` default/maks `3`, tanpa auto-save ke `vendors`) | Bearer token |
| `GET` | `/api/v1/vendors/{vendor_id}` | Mengambil profil & data kurasi/enrichment vendor tersimpan | Bearer token |
| `POST` | `/api/v1/shipping/quotes` | Menghitung quote pengiriman untuk 1 vendor (testing/internal) | Bearer token |
| `GET` | `/api/v1/health` | Status kesehatan API, koneksi MongoDB, & status model loaded | Bearer token |
| `GET` | `/api/v1/models` | Informasi versi aktif Model 1 & Model 2 dari `model_registry` | Bearer token |

Alias transisi `/api/v1/recommend`, `/api/v1/recommend/{request_id}`, dan `/api/v1/shipping/quote` nonaktif secara default. Alias hanya didaftarkan jika `ENABLE_LEGACY_ROUTES=true`, tetap ber-Bearer token, dan tidak ditampilkan di OpenAPI. `/docs`, `/redoc`, serta `/openapi.json` nonaktif default dan hanya aktif dengan `EXPOSE_API_DOCS=true` untuk lokal/test.

`X-Request-ID` adalah ID korelasi transport dan bukan `request_id` domain. Nilai aman `[A-Za-z0-9._-]{8,64}` diteruskan kembali di response; nilai tidak valid diganti UUID. `request_id` rekomendasi selalu UUID yang dibuat server.

### 1.1 Strategi Sinkron vs Asynchronous (`202 Accepted`)
- **Versi awal (Sync-first):** `POST /api/v1/recommendations` mengembalikan hasil langsung jika total latency terjaga di bawah batas aman proxy Hugging Face Spaces (`<= 30` detik dengan budget enrichment ~20–22 detik).
- **Siap migrasi Async (`202 Accepted`):** Setiap request membuat UUID domain dan mencatatnya di `recommendation_logs` dengan status `processing` / `completed` / `failed`. Jika pengujian latensi enrichment sering melampaui 30 detik, endpoint dapat diubah mengembalikan `202 Accepted` + `request_id` dan frontend melakukan polling ke `GET /api/v1/recommendations/{request_id}` tanpa mengubah kontrak respons akhir.
- **Satu penulis log:** hanya `RecommendationService` yang membuat log `processing` lalu melakukan satu update terminal. Node graph (`build_response`) tidak menulis `recommendation_logs`; endpoint `GET` hanya membaca.
- **Kegagalan:** error runner disanitasi menjadi `processing_error` generik tanpa membocorkan pesan exception internal. Kegagalan create/update log dicatat tanpa retry tulis ganda dan tidak mengubah hasil utama.

### 1.1.1 Kontrak `POST /api/v1/ai-discovery`
- **Auth:** sama dengan `/api/v1/recommendations`, wajib `Authorization: Bearer <ORCHESTRATOR_SERVICE_TOKEN>`; gagal `401 {"detail":"Not authenticated"}`.
- **Request:** `UserRequestSchema`. `top_k` default `3` dan maksimal `3` (nilai `> 3` ditolak `422`); `top_k` di luar rentang saat runtime di-clamp ke `1..3`.
- **Pipeline:** `validate_request` -> `discover_external_vendors` (Google Places) -> `normalize_candidates` -> `curate_vendors` -> `rank_vendors` -> `freeze_recommendations` -> `enrich_stage_a` -> `enrich_stage_b_shipping` -> `validate_enrichment` -> `synthesize_response` -> `build_response`. Tidak ada pembacaan `$vectorSearch` internal dan tidak ada auto-save ke koleksi `vendors`.
- **Log:** dicatat oleh `RecommendationService` ke `recommendation_logs` dengan penanda `_route: "ai_discovery"` pada request dan `metadata.mode: "ai_discovery"` pada respons.
- **Respons:** `AiDiscoveryResponse` (`request_id`, `status`, `message`, `summary`, `vendors`, `metadata`). Setiap item `vendors` adalah `PublicVendor` ringkas ditambah `vendor_record` berisi 13 kolom standar dataset (`id`, `keyword`, `nama_toko`, `tipe_toko`, `keakuratan`, `jarak`, `review`, `review_count`, `review_user`, `jam_buka`, `website`, `telephone`, `link_gmaps`) + `place_id`, `source`, dan `location` dengan `geo` GeoJSON `{"type":"Point","coordinates":[longitude, latitude]}`.
- **Review:** `vendor_record.review_user` memuat maksimal 10 review terbaru yang diurutkan menurun berdasarkan `tanggal_review`; tiap review memakai 6 key (`nama`, `foto_profil`, `rating`, `isi_review`, `tanggal_review`, `foto_ulasan`). Serializer juga memotong ulang maksimal 10 item sebagai defense-in-depth.
- **Status HTTP:** `200` untuk `success` / `partial_success` / `no_recommendation`, `422` untuk validasi, `500` untuk `processing_error`.
- **Catatan backend utama:** saat insert `vendor_record` ke `vendors`, tambahkan `embedding_text`, `embedding` (384 dimensi), dan `updated_at` agar vendor baru ikut terindeks Atlas Vector Search; gunakan unique index `id` / sparse unique `place_id` untuk mencegah duplikasi.

### 1.2 Aturan Penentuan `ApiResponseStatus`
- `success`: Minimal 1 rekomendasi tersedia dan seluruh task enrichment pada vendor terpilih selesai tanpa kegagalan/skip kritis.
- `partial_success`: Minimal 1 rekomendasi tersedia, namun sebagian task enrichment (website/product/shipping/synthesis) `failed`, `unavailable`, atau `skipped`.
- `no_recommendation`: Tidak ada vendor berstatus `VALID` setelah internal retrieval maupun Google Maps fallback.
- `validation_error` (HTTP `422`): Payload `UserRequestSchema` tidak valid (mis. total bobot $\neq 1.0$, koordinat di luar batas, `top_k > 3`).
- `processing_error` (HTTP `500`): Kegagalan pada tahap kritis sebelum rekomendasi terbentuk (mis. MongoDB down atau gagal load model).

---

## 2. Matriks Testing Wajib (`tests/`)

Agent implementasi wajib menulis unit dan integration test yang mencakup seluruh skenario berikut:

| File Test | Skenario Uji | Kriteria Lulus |
| :--- | :--- | :--- |
| `test_schemas.py` | Bobot ranking $\neq 1.0$, `top_k > 3`, koordinat tidak valid, `item_value` kosong | Ditolak Pydantic (`ValidationError`); field opsional tetap `None` |
| `test_retrieval.py` | Kandidat internal cukup vs tidak cukup; vendor sama muncul di MongoDB & Google Places | Fallback hanya jalan saat `VALID < target`; deduplikasi menyisakan 1 identitas |
| `test_curation.py` | Output Model 1 (`VALID`, `UNCERTAIN`, `INVALID`); kandidat Google Maps dengan fitur parsial | `INVALID` dan `UNCERTAIN` tidak masuk ranking; input eksternal tidak crash |
| `test_ranking.py` | Perubahan bobot user; vendor dengan `rating=None`; **Ranking Invariance Test** | Urutan berubah sesuai bobot; `(vendor_id, rank, ranking_score)` sebelum & sesudah enrichment identik |
| `test_enrichment.py` | Website timeout; URL SSRF (`http://127.0.0.1`, `169.254.169.254`); harga tidak ditemukan; konten web berisi prompt injection | Task lain tetap selesai; SSRF diblokir; harga `None` & `not_found`; rank tidak berubah |
| `test_api_recommendation.py` | Roundtrip POST/GET kanonik, payload invalid, error runner, single-writer log, kegagalan create/update, GET read-only | Hanya `RecommendationService` yang menulis; tepat satu create dan satu update terminal; error internal tidak bocor |
| `test_phase2_security.py` | Seluruh `/api/v1/*` tanpa token, variasi Bearer salah, secret kosong, `/health` publik, `X-Request-ID`, docs, alias legacy | `401` seragam, health publik minimal, ID tidak valid diganti UUID, docs/legacy tertutup default |
| `test_shipping.py` | `weight` kosong; `item_value` kosong; provider belum aktif; API gagal; request duplikat | Mengembalikan `skipped` atau `failed` dengan alasan jelas; rekomendasi utama tetap returned; cache/idempotency mencegah hit ganda |
| `test_graph.py` | End-to-end graph (mocked external APIs): normal, partial failure, dan zero valid vendors | Menghasilkan `success`, `partial_success`, dan `no_recommendation` sesuai jalur state |

---

## 3. Konfigurasi Deployment Hugging Face Spaces

### 3.1 Entry Point Gradio SDK (`app.py`) & Runtime
- Space memakai Hugging Face **Gradio SDK**, bukan Docker (`sdk: gradio`, `app_file: app.py` pada metadata `README.md`).
- Port default Hugging Face Spaces adalah **`7860`**. `app.py` me-mount Gradio di `/` di atas aplikasi FastAPI yang sama dan menjalankan Uvicorn:
  ```python
  import gradio as gr
  import uvicorn

  from app.main import app as api_app

  with gr.Blocks() as demo:
      gr.Markdown("## Vendor Procurement Orchestrator API")
      gr.Markdown("Status: **Running**. Gunakan endpoint `/api/v1/*` dengan Bearer Token.")

  app = gr.mount_gradio_app(api_app, demo, path="/")

  if __name__ == "__main__":
      uvicorn.run(app, host="0.0.0.0", port=7860)
  ```
- `app.py` menambahkan route FastAPI sebelum mount Gradio di `/` sehingga `/api/v1/*` dan `/health` tidak tertutup halaman status. Hanya `/` yang menjadi halaman status publik; API tetap memakai Bearer token.
- `app_state.settings` pada `create_app(settings)` menjadi sumber konfigurasi auth/health yang eksplisit dan dapat diuji tanpa bergantung pada `.env` lokal.
- `requirements.txt` hanya dependensi runtime/Space (termasuk `gradio`); dependensi test (`pytest`, `pytest-asyncio`, `mongomock`) ada di `requirements-dev.txt`.
- `Dockerfile` dan `.dockerignore` tidak dipakai pada mode Gradio SDK.
- **Environment Variables (`.env.example`):**
  - `ORCHESTRATOR_SERVICE_TOKEN` (wajib; isi melalui HF Space Secrets, jangan commit nilai nyata)
  - `ENABLE_LEGACY_ROUTES` (default `false`; alias transisi tetap butuh token bila `true`)
  - `EXPOSE_API_DOCS` (default `false`; hanya `true` untuk lokal/test)
  - `LLM_BASE_URL` (default `https://openrouter.ai/api/v1`; bisa diganti ke `https://router.huggingface.co/v1` atau provider OpenAI-compatible lain)
  - `OPENROUTER_API_KEY` (atau `LLM_API_KEY` / `EMBEDDING_API_KEY`)
  - `LLM_MODEL` (mis. `google/gemini-2.5-flash` atau model `:free` / open-weights di OpenRouter)
  - `EMBEDDING_MODEL` (mis. `openai/text-embedding-3-small`)
  - `EMBEDDING_DIMENSIONS` (mis. `1536`, harus sama dengan Atlas Vector Search Index)
  - `MONGODB_URI`
  - `MONGODB_DB_NAME`
  - `GOOGLE_PLACES_API_KEY`
  - `SHIPPING_PROVIDER` (opsional; default `"none"` / adapter disabled hingga dipilih)
  - `SHIPPING_API_KEY` (opsional)
  - `NOMINATIM_USER_AGENT` (mis. `procurement-recommender/1.0`)
  - `REQUEST_TIMEOUT_SEC`

---

## 4. Roadmap Implementasi (8 Fase) & Pembagian Tim

Jangan langsung membangun agent Gemini sebelum kontrak data, database, dan pipeline ML deterministik stabil.

1. **Fase 1 — Contract & Foundation:** Pydantic schemas (`app/schemas/`), FastAPI skeleton, koneksi async MongoDB, logging & `request_id`, `/health`.
2. **Fase 2 — Data Prep, Vector Seeding & Database:** Parse `link_gmaps` dataset 120 vendor (`lat`, `lon`, `place_id`), buat `embedding_text` + vector via OpenRouter, upsert ke MongoDB Atlas, buat indeks `2dsphere` & Atlas Vector Search (`vendor_vector_index`), dan repository layer.
3. **Fase 3 — ML Inference Services:** Konfirmasi kolom fitur & artefak `.joblib` Model 1 + baseline Model 2, `model_loader.py` saat startup, unit test inferensi.
4. **Fase 4 — Retrieval & Curation Workflow:** Internal retrieval, Google Places discovery fallback, normalisasi & deduplikasi, integrasi Model 1 & loop fallback pasca-kurasi.
5. **Fase 5 — Ranking Workflow:** Implementasi formula normalisasi jarak, Bayesian rating, log review count, bobot dinamis, `freeze_recommendations`, dan uji *ranking invariance*.
6. **Fase 6 — Enrichment & Shipment:** Google Places Details, `website_tool` (`ddgs` + `httpx` + `trafilatura` + SSRF guard), `product_extractor` (Gemini structured output), `district_tool` (device coords + Nominatim), `shipping_service` + `quota_service`.
7. **Fase 7 — LangGraph End-to-End & Synthesis:** Rangkai seluruh graph (`builder.py`), staged parallel enrichment, Gemini `synthesis_agent`, `build_response`, dan fallback error handling.
8. **Fase 8 — Testing & HF Spaces Deployment:** Jalankan seluruh test suite, uji kegagalan parsial & timeout, deploy dengan Gradio SDK (`app.py`) ke Hugging Face Spaces, dan integrasi dengan frontend.

### Pembagian Peran Tim

| Peran | Fokus Utama |
| :--- | :--- |
| **Data Scientist 1** | Cleaning dataset vendor, validasi label `keakuratan`, kualitas & kelengkapan atribut dataset |
| **Data Scientist 2** | Feature engineering, pipeline `.joblib` Model 1 & parameter kalibrasi Model 2, evaluasi |
| **AI Engineer 1** | FastAPI, Pydantic contracts, LangGraph state/edges/nodes, integrasi Model 1 & Model 2 |
| **AI Engineer 2** | Tools gratis (`ddgs`, `httpx`, Nominatim), Google Places, Gemini prompts/structured output, `shipping_service` |
| **Fullstack Developer** | MongoDB setup, integrasi geolocation device di frontend, konsumsi API, deployment bersama AI Engineer |
