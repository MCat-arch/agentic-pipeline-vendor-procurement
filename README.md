---
title: Vendor Procurement Orchestrator
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
short_description: AI Orchestrator API for Vendor Procurement
---

# Procurement Recommender - Agentic Vendor Procurement Pipeline

Decision-support system untuk merekomendasikan vendor pengadaan barang. Sistem **bukan** sistem transaksi: tidak ada pemesanan atau pembayaran otomatis.

Alur utama (`app/graph/`): `validate_request → retrieve_internal_vendors (MongoDB Atlas Vector Search) → normalize_candidates → curate_vendors (Model 1) → [discover_external_vendors (Google Places) bila VALID < top_k] → rank_vendors (Model 2 CBF) → freeze_recommendations → enrich_stage_a (Business + Product paralel) → enrich_stage_b_shipping → validate_enrichment → synthesize_response (LLM + fallback deterministik) → build_response`.

## Struktur

| Path | Isi |
| :--- | :--- |
| `app.py` | Entry point Hugging Face Space (Gradio SDK): mount FastAPI + halaman status Gradio di `/` |
| `app/api/` | FastAPI: `recommendation`, `vendors`, `shipping`, `health`, `models` |
| `app/graph/` | State LangGraph, edges, builder, runner, 12 node |
| `app/services/` | Retrieval, curation (Model 1), ranking (Model 2), enrichment, shipping, quota, dan `RecommendationService` sebagai satu-satunya penulis `recommendation_logs` |
| `app/tools/` | Google Places, website (ddgs + httpx + trafilatura + SSRF guard), product prompt, district (Nominatim), shipping adapter |
| `app/agents/` | `ProductExtractor`, `SynthesisAgent` (OpenRouter/OpenAI-compatible, structured output) |
| `app/models/` | Loader artefak `.joblib` |
| `app/database/` | Koneksi async MongoDB, indeks, repository |
| `app/schemas/` | Kontrak Pydantic v2 |
| `data/` | Tabel referensi `district_code_mapping.json` |
| `models/` | Artefak model `.joblib` Model 1 dan Model 2 |
| `docs/` | Spesifikasi teknis (`00`-`05`), `MIGRATION_LOG.md`, `PROGRESS_REPORT.md` |
| `tests/` | Unit & integration test (pytest, mongomock) |
| `requirements.txt` | Dependensi runtime/Space saja (termasuk Gradio) |
| `requirements-dev.txt` | Dependensi test lokal (`-r requirements.txt` + pytest/mongomock) |

## Menjalankan Lokal

Prasyarat: Python 3.11+ dan MongoDB (Atlas atau lokal).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt

# Salin konfigurasi lalu isi kredensial dan ORCHESTRATOR_SERVICE_TOKEN sendiri
Copy-Item .env.example .env

# Opsional: buat indeks & seed data vendor (butuh MongoDB aktif)
.\.venv\Scripts\python scripts\init_mongodb_indexes.py
.\.venv\Scripts\python scripts\seed_mongodb_vectors.py

# Jalankan gabungan halaman status Gradio + FastAPI (port 7860)
.\.venv\Scripts\python app.py
```

Halaman status Gradio tersedia di `http://127.0.0.1:7860/`. Semua endpoint `/api/v1/*` wajib header `Authorization: Bearer <ORCHESTRATOR_SERVICE_TOKEN>`; bila token server kosong, permintaan selalu ditolak `401`. Dokumentasi interaktif di `/docs` hanya aktif bila `EXPOSE_API_DOCS=true` (untuk lokal/test).

Untuk mode FastAPI saja tanpa halaman Gradio: `.\.venv\Scripts\python -m uvicorn app.main:app --reload --port 7860`. Jangan memakai `uvicorn app:app` karena nama `app` lebih dulu merujuk ke package `app/`.

## Environment Penting

Lihat `.env.example` untuk daftar lengkap. Di Hugging Face Space, isi nilai rahasia melalui **Settings -> Variables and secrets**, bukan file `.env`.

- `ORCHESTRATOR_SERVICE_TOKEN` - **wajib** untuk mengakses seluruh `/api/v1/*` sebagai `Authorization: Bearer <token>`. Secret kosong membuat endpoint terproteksi gagal tertutup (`401 Not authenticated`).
- `ENABLE_LEGACY_ROUTES=false` - default. Bila `true`, alias transisi `/api/v1/recommend`, `/api/v1/recommend/{request_id}`, dan `/api/v1/shipping/quote` didaftarkan dan tetap wajib Bearer token.
- `EXPOSE_API_DOCS=false` - default. `/docs`, `/redoc`, dan `/openapi.json` hanya aktif bila `true` untuk lokal/test.
- `LLM_BASE_URL`, `OPENROUTER_API_KEY` (atau `LLM_API_KEY`), `LLM_MODEL`, `SYNTHESIS_MODEL` - ekstraksi produk & sintesis penjelasan.
- `EMBEDDING_PROVIDER=fastembed`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS=384` - embedding query lokal.
- `MONGODB_URI`, `MONGODB_DB_NAME` - database.
- `GOOGLE_PLACES_API_KEY` - discovery fallback & business enrichment (opsional).
- `SHIPPING_PROVIDER`, `SHIPPING_API_KEY`, `SHIPPING_BASE_URL` - adapter api.co.id Courier v2 (opsional; kosong/`none` -> status `skipped`).
- `DISTRICT_CODE_MAPPING_PATH` - tabel referensi `kecamatan -> district_code` 6 digit (`data/district_code_mapping.json`). Tanpa tabel ini kode wilayah tidak pernah dikarang; shipping akan `skipped` dengan alasan `DISTRICT_CODE_NOT_AVAILABLE`.
- Timeout & budget: `PLACES_TIMEOUT_SEC`, `WEB_SEARCH_FETCH_TIMEOUT_SEC`, `LLM_EXTRACTION_TIMEOUT_SEC`, `SHIPPING_TIMEOUT_SEC`, `ENRICHMENT_TOTAL_BUDGET_SEC`, `ENRICHMENT_CONCURRENCY_LIMIT`.

## Endpoint Aktual

| Method | Path | Akses | Fungsi |
| :---: | :--- | :--- | :--- |
| `GET` | `/` | Publik | Halaman status Gradio (hanya informasi, tanpa logika bisnis) |
| `GET` | `/health` | Publik | Liveness minimal, persis `{"status":"ok"}`, tanpa ping DB atau detail model |
| `POST` | `/api/v1/recommendations` | Bearer token | Jalankan pipeline rekomendasi (sync-first). Status: `success`, `partial_success`, `no_recommendation` (200), `validation_error` (422), `processing_error` (500) |
| `GET` | `/api/v1/recommendations/{request_id}` | Bearer token | Ambil hasil/status tersimpan (200, 202 `processing`, 404, 422 untuk `validation_error`, 500) |
| `GET` | `/api/v1/vendors/{vendor_id}` | Bearer token | Profil vendor + hasil kurasi + cache enrichment aktif |
| `POST` | `/api/v1/shipping/quotes` | Bearer token | Quote ongkos kirim 1 vendor (internal/testing) |
| `GET` | `/api/v1/health` | Bearer token | Status API, koneksi MongoDB, status model |
| `GET` | `/api/v1/models` | Bearer token | Versi & status artefak Model 1 & Model 2 |

Catatan kontrak Tahap 2:
- Route kanonik adalah `/api/v1/recommendations`, `/api/v1/recommendations/{request_id}`, `/api/v1/vendors/{vendor_id}`, `/api/v1/shipping/quotes`, `/api/v1/health`, `/api/v1/models`, dan `/health` publik.
- Alias legacy (`/api/v1/recommend`, `/api/v1/recommend/{request_id}`, `/api/v1/shipping/quote`) nonaktif secara default; hanya didaftarkan dengan `ENABLE_LEGACY_ROUTES=true` dan tetap terproteksi token.
- `X-Request-ID` adalah ID korelasi transport: nilai `[A-Za-z0-9._-]{8,64}` diterima dan dikembalikan; nilai lain diganti UUID. `request_id` domain rekomendasi selalu UUID buatan server.
- `RecommendationService` adalah satu-satunya pemilik tulis `recommendation_logs` (create `processing`, lalu satu update terminal). API hanya memanggil service; node graph tidak menulis log dan `GET` hanya membaca.
- Repo ini hanya orchestrator: gateway, autentikasi pengguna akhir, CORS publik, dan penyimpanan riwayat pengguna bukan bagian scope di sini.

## Test

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
```

Status terakhir Tahap 2: **168 passed** (2 warning lingkungan dari dependensi, bukan kegagalan test).

## Deployment (Hugging Face Spaces - Gradio SDK)

Space: [khoerunnisautami/vendor-procurement](https://huggingface.co/spaces/khoerunnisautami/vendor-procurement)

- Metadata Gradio ada di awal `README.md` (`sdk: gradio`, `app_file: app.py`).
- `app.py` menjalankan Uvicorn di `0.0.0.0:7860`, me-mount Gradio di `/`, dan mempertahankan route FastAPI di `/api/v1/*`.
- Space memasang dependensi dari `requirements.txt`; dependensi test tidak ikut terpasang.
- Tidak ada `Dockerfile` atau `.dockerignore`; deployment tidak memakai Docker.
- Isi kredensial runtime melalui **Space Settings -> Variables and secrets**. Jangan menaruh `.env` di repo.
- Gunakan database MongoDB Atlas khusus Space yang terpisah dari produksi; siapkan indeksnya dari lokal dengan `scripts/init_mongodb_indexes.py` sebelum menjalankan pipeline.
- Sebelum Space dibuka untuk trafik nyata, pastikan `ORCHESTRATOR_SERVICE_TOKEN` terisi kuat di **Space Settings -> Variables and secrets**, `ENABLE_LEGACY_ROUTES=false`, dan `EXPOSE_API_DOCS=false` (atau tidak diisi karena default tertutup). Verifikasi `GET /health` publik, `GET /api/v1/models` menolak tanpa token dan sukses dengan Bearer, serta `/docs`, `/openapi.json`, dan route legacy mengembalikan 404.

## Invarian & Batasan

- **Ranking freeze:** urutan `(vendor_id, rank, ranking_score)` tidak boleh berubah setelah enrichment (divalidasi `validate_ranking_invariant`).
- **No fabricated numbers:** harga, berat, stok, tarif kosong -> `null` + status eksplisit.
- **Prompt injection isolation:** teks website dibungkus `<untrusted_vendor_page>` dan tag penutup palsu disanitasi.
- **SSRF guard:** hanya http/https, IP privat/loopback/link-local ditolak, validasi diulang setiap redirect (maks. 3), ukuran body dibatasi.
- **LLM tidak pernah** menentukan VALID/INVALID, menghitung skor, atau mengubah urutan vendor.
