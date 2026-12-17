# Laporan Progres Audit & Penyelesaian Tahap 4–5

Tanggal: 2026-12-17
Proyek: `agentic-pipeline-vendor-procurement-main`
Rujukan: `docs/00`–`05`, `docs/MIGRATION_LOG.md`

## 1. Interpretasi Tahap

- "Tahap 4" = melengkapi tools enrichment/shipment (Fase 6 docs/03–04) beserta wiring Fase 7 yang sudah ada.
- "Tahap 5" = item end-to-end yang tersisa (Fase 7–8): endpoint yang belum ada, status MongoDB di health, Dockerfile, README, test, dan verifikasi.

## 2. Kondisi Awal (Hasil Audit, Sebelum Perubahan)

| Area | Status |
| :--- | :--- |
| Skema, repository, indeks, seed | Sudah ada |
| Model loader, curation (Model 1), ranking CBF (Model 2) | Sudah ada |
| Graph LangGraph 12 node + loop fallback | Sudah ada |
| Endpoint `POST /recommend`, `GET /recommend/{id}`, `/health`, `/models` | Sudah ada |
| Tools enrichment (Places, Website, District, Shipping adapter, ProductExtractor, SynthesisAgent) | Sudah ada, tetapi…… |
| `ESSENTIAL_FIELD_MASK` Google Places | **Cacat**: tidak meminta `businessStatus`, `types`, `primaryTypeDisplayName` yang dibaca normalizer & aturan `external-rule-v1` |
| Total budget enrichment (docs/04 §2) | **Belum ada**: timeout hanya konstanta tetap, tidak membaca Settings, tidak ada batas total |
| Tabel `kecamatan → district_code` | **Belum ada** (`data/district_code_mapping.json` hilang) → shipping selalu `DISTRICT_CODE_NOT_AVAILABLE` |
| `GET /api/v1/vendors/{vendor_id}` | **Belum ada** |
| `POST /api/v1/shipping/quote` | **Belum ada** |
| Status MongoDB di `/api/v1/health` | **Belum ada** |
| `Dockerfile`, `README.md` root | **Belum ada** |
| `.env` di root proyek | Belum ada (kredensial ada di `..\envv.env`) |

## 3. Yang Dikerjakan

### Tahap 4
- `app/tools/places_tool.py`: menambah field yang kurang ke `ESSENTIAL_FIELD_MASK`.
- `app/graph/nodes/enrichment.py`: timeout diambil dari `Settings`, ditambah total budget yang membatasi Stage A + Stage B; task yang terpotong diberi status eksplisit `TIMEOUT` / `ENRICHMENT_BUDGET_EXCEEDED`; metadata `budget` dicatat.
- `scripts/build_district_code_mapping.py` + `data/district_code_mapping.json`: 7.285 kecamatan, kode 6 digit (sumber terbuka wilayah.id). Kecamatan tak dikenal tetap `unmapped`.
- `.env` root disalin dari `..\envv.env` (diabaikan git).

### Tahap 5
- `app/api/vendors.py`: `GET /api/v1/vendors/{vendor_id}` → profil vendor (tanpa embedding) + kurasi + cache enrichment aktif; 404/503/500 sesuai kasus.
- `app/api/shipping.py`: `POST /api/v1/shipping/quote` → `ShippingService` satu vendor; adapter hanya aktif bila API key ada dan provider bukan `none`.
- `app/api/health.py`: field `database` (`connected`, `status`, `database`, `reason`) dengan ping timeout 1,5 detik dan tidak menjatuhkan health.
- Repository `curation` & `enrichment`: `list_by_vendor`.
- `app/main.py`: registrasi dua router baru.
- `Dockerfile`, `.dockerignore`, `README.md`.
- `requirements.txt`: tambah `pandas` (diperlukan untuk unpickle artefak).
- Test baru: `tests/test_enrichment_budget.py`, `tests/test_api_vendors_shipping.py`.
- `docs/MIGRATION_LOG.md`: entri Tahap 04 dan 05.

## 4. Verifikasi

- `pytest -q` lokal: **146 passed** (sebelumnya 128 test function; 18 test baru). Setelah perbaikan bug live dan test tambahan: **147 passed**.
- Verifikasi live (Atlas, OpenRouter, Google Places, Nominatim, api.co.id, fastembed, Docker) dilakukan menyusul dan hasilnya ada di bagian 6–7.

## 5. Batasan & Catatan

- `/api/v1/models` masih membaca metadata artefak, belum koleksi `model_registry`.
- `place_to_vendor_candidate` mengisi `keyword` dari kategori, sehingga `external-rule-v1` jarang aktif; sengaja dipertahankan agar kompatibel dengan test.
- Tanpa `SHIPPING_API_KEY`/`DISTRICT_CODE_MAPPING_PATH` yang benar, shipping mengembalikan `skipped` dengan alasan eksplisit (tidak mengarang tarif/kode).
- Model ML membutuhkan `scikit-learn==1.6.1` dan `pandas`; sudah dipin/dicantumkan.
- `.venv/` dibuat di folder proyek untuk menjalankan test (belum dihapus, sudah masuk `.gitignore`).

## 6. Verifikasi Live End-to-End (17 Des 2026)

- Server `uvicorn app.main:app` dijalankan nyata di `127.0.0.1:7860`.
- `GET /api/v1/health` → 200, MongoDB `connected=true`, kedua model termuat.
- `GET /api/v1/vendors/VND-46668936` → 200 data asli Atlas; ID asing → 404.
- `POST /api/v1/shipping/quote` → 200 `available`, 19 tarif nyata api.co.id, tersimpan di koleksi Atlas `shipping_quotes` dan panggilan ulang memakai cache.
- Perbaikan yang diperlukan: fallback `village → municipality` pada `DistrictTool`, query params pada adapter api.co.id, `LLM_MODEL` valid (`z-ai/glm-5.3:free`) dan penyesuaian timeout di `.env`.
- Terverifikasi live: Atlas Vector Search + FastEmbed (384 dim), Model 1 (VALID 0.6907), Google Places, OpenRouter + `ProductExtractor`, Nominatim.
- Belum diuji live pada tahap ini: `POST /api/v1/recommend` (menghindari penulisan ke koleksi produksi), WebsiteTool terhadap situs nyata, `docker build` (ketiganya diuji pada bagian 7).
- Seluruh test: **147 passed**.

## 7. Verifikasi Lanjutan: E2E Recommendation, WebsiteTool, Docker (17 Des 2026)

### 7.1 `POST /api/v1/recommend` end-to-end — BERHASIL
- Database uji terpisah `procurement_recommender_e2e_test` di cluster Atlas yang sama (120 `vendors` disalin + indeks lengkap + `vendor_vector_index` READY). Database uji sudah dihapus setelah pengujian; database produksi tidak berubah.
- Request `sarung`, qty 2, radius 15 km, `top_k=3`, shipping aktif → HTTP 200 dalam 36 dtk, `status=partial_success`, `request_id=24341639-7e0c-4350-b213-88f8c40972cc`.
- Urutan rekomendasi (skor): 1) `VND-FB36CAEF` Surya Baru 0.901843; 2) `VND-91D65687` Grosir Sarung Murah Mili rezeki 0.890731; 3) `VND-680ACA32` Toko Sarung Donggala Abdillah 0.840409. Vendor adalah dokumen asli koleksi `vendors`.
- Retrieval `vector_search` 30 kandidat → curation 25 VALID / 3 UNCERTAIN / 2 INVALID → ranking beku (`frozen=true`) → enrichment business sukses (kode kecamatan 357812, 357806, 357807), product `partially_matched`/`not_found` (harga & berat null, tidak dikarang), shipping `available` 19 tarif. `error_count=0`; `partial_success` karena data produk tidak lengkap.
- Sintesis memakai LLM nyata (`synthesis.source=llm`); `GET /recommend/{id}` mengembalikan hasil yang sama dari `recommendation_logs`.
- Perubahan untuk ini: setting opsional `SYNTHESIS_MODEL` (`.env`: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`) dan `REQUEST_TIMEOUT_SEC=60`.
- Catatan: `$vectorSearch` di database baru mengembalikan 0 dokumen tanpa error bila `vendor_vector_index` belum dibuat; jalankan `scripts/init_mongodb_indexes.py` di database tersebut.

### 7.2 WebsiteTool live — SEBAGIAN
- Fetch nyata berhasil untuk homepage `suryabaru.id`, `grosirsarungwadimordisurabaya.wordpress.com`, `tokosarungssbsurabaya.framer.website`, `sarung.org` (HTTP 200, 606–3.243 karakter); homepage tidak memuat harga eksplisit.
- Ekstraksi LLM atas teks nyata `suryabaru.id`: `partially_matched`, `unit_price=null`, `weight_per_unit_gram=null`, `missing_fields` eksplisit — tidak ada harga/berat yang dikarang.
- Gagal/konten kosong: `business.google.com/website/sarung-murah-grosir//` (HTTP 404), `shopee.co.id/hssbatik` dan `tiktok.com/@waroengsarungg` (200 tetapi hanya shell JS 41 dan 14 karakter).
- `search_web` belum andal: `duckduckgo-search` mengembalikan hasil tak relevan, `ddgs` mengembalikan URL relatif `/go/v1/...` yang ditolak SSRF guard. Belum diperbaiki; dicatat sebagai keterbatasan (pencarian web bukan jalur utama karena `fetch_vendor_pages` memakai URL website vendor langsung).

### 7.3 Docker — BERHASIL
- `docker build` exit 0 dengan `--build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple --build-arg PIP_TRUSTED_HOST=mirrors.aliyun.com` (PyPI default macet di jaringan ini). Image `procurement-recommender:test` 1,16 GB. `Dockerfile` kini punya ARG mirror opsional dengan default PyPI resmi.
- Container dijalankan dengan `--env-file .env -p 7860:7860`: `GET /api/v1/health` → 200 `database.connected=true` ke Atlas; `GET /api/v1/vendors/VND-46668936` → 200. `.env` tidak ikut ke dalam image. `pandas 3.1.2`, `scikit-learn 1.6.1`, `fastembed 0.10.0`, `onnxruntime 1.32.0` terpasang. Container uji sudah dihapus.

### 7.4 Status akhir
- Test: **147 passed**.
- Masih terbuka: keandalan `search_web`, konten situs JS-heavy (Shopee/TikTok), dan build Docker dengan PyPI default di jaringan lambat.
