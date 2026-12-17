# Procurement Recommender — Agentic Vendor Procurement Pipeline

Decision-support system untuk merekomendasikan vendor pengadaan barang. Sistem **bukan** sistem transaksi: tidak ada pemesanan atau pembayaran otomatis.

Alur utama (`app/graph/`): `validate_request → retrieve_internal_vendors (MongoDB Atlas Vector Search) → normalize_candidates → curate_vendors (Model 1) → [discover_external_vendors (Google Places) bila VALID < top_k] → rank_vendors (Model 2 CBF) → freeze_recommendations → enrich_stage_a (Business + Product paralel) → enrich_stage_b_shipping → validate_enrichment → synthesize_response (LLM + fallback deterministik) → build_response`.

## Struktur

| Path | Isi |
| :--- | :--- |
| `app/api/` | FastAPI: `recommendation`, `vendors`, `shipping`, `health`, `models` |
| `app/graph/` | State LangGraph, edges, builder, runner, dependencies, 12 node |
| `app/services/` | Retrieval, curation (Model 1), ranking (Model 2), enrichment, shipping, quota |
| `app/tools/` | Google Places, website (ddgs + httpx + trafilatura + SSRF guard), product prompt, district (Nominatim), shipping adapter |
| `app/agents/` | `ProductExtractor`, `SynthesisAgent` (OpenRouter/OpenAI-compatible, structured output) |
| `app/models/` | Loader artefak `.joblib` |
| `app/database/` | Koneksi async MongoDB, indeks, repository |
| `app/schemas/` | Kontrak Pydantic v2 |
| `docs/` | Spesifikasi teknis (`00`–`05`), `MIGRATION_LOG.md`, `PROGRESS_REPORT.md` |
| `tests/` | Unit & integration test (pytest, mongomock) |

## Menjalankan Lokal

Prasyarat: Python 3.11+ dan MongoDB (Atlas atau lokal).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

# Salin konfigurasi lalu isi kredensial Anda sendiri
Copy-Item .env.example .env

# Mopsional: buat indeks & seed data vendor (butuh MongoDB aktif)
.\.venv\Scripts\python scripts\init_mongodb_indexes.py
.\.venv\Scripts\python scripts\seed_mongodb_vectors.py

# Jalankan API
.\.venv\Scripts\python -m uvicorn app.main:app --reload --port 7860
```

Dokumentasi interaktif: `http://127.0.0.1:7860/docs`.

## Environment Penting

Lihat `.env.example` untuk daftar lengkap.

- `LLM_BASE_URL`, `OPENROUTER_API_KEY` (atau `LLM_API_KEY`), `LLM_MODEL` — ekstraksi produk & sintesis penjelasan.
- `EMBEDDING_PROVIDER=fastembed`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS=384` — embedding query lokal.
- `MONGODB_URI`, `MONGODB_DB_NAME` — database.
- `GOOGLE_PLACES_API_KEY` — discovery fallback & business enrichment (opsional).
- `SHIPPING_PROVIDER`, `SHIPPING_API_KEY`, `SHIPPING_BASE_URL` — adapter api.co.id Courier v2 (opsional; kosong/`none` → status `skipped`).
- `DISTRICT_CODE_MAPPING_PATH` — tabel referensi `kecamatan → district_code` 6 digit (`data/district_code_mapping.json`). Tanpa tabel ini kode wilayah tidak pernah dikarang; shipping akan `skipped` dengan alasan `DISTRICT_CODE_NOT_AVAILABLE`.
- Timeout & budget: `PLACES_TIMEOUT_SEC`, `WEB_SEARCH_FETCH_TIMEOUT_SEC`, `LLM_EXTRACTION_TIMEOUT_SEC`, `SHIPPING_TIMEOUT_SEC`, `ENRICHMENT_TOTAL_BUDGET_SEC`, `ENRICHMENT_CONCURRENCY_LIMIT`.

## Endpoint

| Method | Path | Fungsi |
| :---: | :--- | :--- |
| `POST` | `/api/v1/recommend` | Jalankan pipeline rekomendasi (sync-first). Status: `success`, `partial_success`, `no_recommendation` (200), `validation_error` (422), `processing_error` (500) |
| `GET` | `/api/v1/recommend/{request_id}` | Ambil hasil/status tersimpan (200, 202 `processing`, 404, 500) |
| `GET` | `/api/v1/vendors/{vendor_id}` | Profil vendor + hasil kurasi + cache enrichment aktif |
| `POST` | `/api/v1/shipping/quote` | Quote ongkos kirim 1 vendor (internal/testing) |
| `GET` | `/api/v1/health` | Status API, koneksi MongoDB, status model |
| `GET` | `/api/v1/models` | Versi & status artefak Model 1 & Model 2 |

## Test

```powershell
.\.venv\Scripts\python -m pytest -q
```

## Deployment (Hugging Face Spaces / Docker)

```powershell
docker build -t procurement-recommender .
docker run --rm -p 7860:7860 --env-file .env procurement-recommender
```

Container mendengarkan pada port `7860`. Jangan menaruh file `.env` di dalam image; gunakan Secrets/Environment Variables HF Spaces.

## Invarian & Batasan

- **Ranking freeze:** urutan `(vendor_id, rank, ranking_score)` tidak boleh berubah setelah enrichment (divalidasi `validate_ranking_invariant`).
- **No fabricated numbers:** harga, berat, stok, tarif kosong → `null` + status eksplisit.
- **Prompt injection isolation:** teks website dibungkus `<untrusted_vendor_page>` dan tag penutup palsu disanitasi.
- **SSRF guard:** hanya http/https, IP privat/loopback/link-local ditolak, validasi diulang setiap redirect (maks. 3), ukuran body dibatasi.
- **LLM tidak pernah** menentukan VALID/INVALID, menghitung skor, atau mengubah urutan vendor.
