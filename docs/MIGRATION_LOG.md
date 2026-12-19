# Migration & Change Log

## 2026-12-17 — Migrasi Dataset Awal & Vector Embeddings ke MongoDB Atlas

### Ringkasan Perubahan
- **Sumber Dataset:** `dataset/handuk_sarung_kardus_combine_clean.xlsx` (sheet `clean_data`, `120` baris).
- **Target MongoDB:** Database `procurement_recommender`, koleksi `vendors`.
- **Hasil Upsert:** `upserted=120`, `matched=0`, `modified=0`, `missing_coords=0` (seluruh `120` vendor berhasil diekstrak `latitude`, `longitude`, dan `place_id` dari `link_gmaps`).
- **Model Embedding:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed` (ONNX lokal, `384` dimensi, gratis tanpa kuota API).
- **Indeks yang Dibuat:**
  - `idx_vendor_id_unique` (`id` ascending, unique)
  - `idx_place_id_sparse_unique` (`place_id` ascending, sparse unique)
  - `idx_location_2dsphere` (`location.geo` `2dsphere`, GeoJSON `[longitude, latitude]`)
  - `idx_keyword` (`keyword` ascending)
  - `vendor_vector_index` (Atlas Vector Search Index pada `embedding`, `numDimensions=384`, `similarity="cosine"`, filter `keyword` & `source`)

### File yang Ditambahkan / Diperbarui
- `app/schemas/` (`enums.py`, `request.py`, `vendor.py`, `product.py`, `enrichment.py`, `shipping.py`, `response.py`, `__init__.py`)
- `app/database/mongodb.py` (`AsyncMongoClient` dengan `certifi` TLS)
- `scripts/seed_mongodb_vectors.py` (script migrasi idempoten)
- `app/config.py`, `.env.example`, `requirements.txt` (dukungan `fastembed` + `certifi` TLS)
- `tests/test_schemas.py`

## 2026-12-17 — Tahap 01 Lanjutan: Koleksi, Indeks & Repository Layer

- `app/database/indexes.py`: satu sumber spesifikasi 7 koleksi + indeks (unique, sparse, `2dsphere`, TTL `expires_at`, Atlas Vector Search `vendor_vector_index`), plus `ensure_all_indexes` dan `ensure_vendors_vector_index`.
- `app/database/repositories/`: `vendor_repository.py` (`$geoNear` + `$vectorSearch` + mapping ke `VendorSchema`), `product_repository.py`, `curation_repository.py`, `enrichment_repository.py` (cek kedaluwarsa cache), `shipping_repository.py` (idempotensi quote pertama menang), `log_repository.py`, `model_registry_repository.py`, dan dependency FastAPI di `__init__.py`.
- `scripts/init_mongodb_indexes.py`: inisialisasi idempoten seluruh koleksi/indeks; `scripts/seed_mongodb_vectors.py` kini memakai spesifikasi indeks yang sama.
- Test: `tests/test_indexes.py`, `tests/test_repositories.py` (+ `tests/conftest.py` pembungkus mongomock async). Total 38 test lulus.
- Belum diverifikasi ke Atlas: koneksi SSL ke cluster gagal dari jaringan mesin ini saat pengecekan, jadi `$geoNear`/`$vectorSearch` diuji lewat bentuk pipeline dan data tiruan.

## 2026-12-17 - Tahap 02: Model 1 (Kurasi) & Model 2 (Ranking CBF)

### Ringkasan Perubahan
- `app/models/model_loader.py`: singleton `ModelLoader`/`model_loader` yang memuat kedua artefak `.joblib` sekali saat startup `lifespan`. Artefak hilang/rusak tidak menjatuhkan aplikasi; error disimpan dan dilaporkan lewat status. Versi Model 1 = `1.0.0` (metadata tidak ada di artefak), versi Model 2 = `2.0.0-ready2use` dari artefak.
- `app/services/curation_service.py`: inferensi Model 1 berupa pipeline teks TF-IDF word+char. Template fitur: `Produk training: <keyword> Tipe toko: <tipe_toko> Nama toko: <nama_toko>`; field kosong diisi `unknown`. Kelas `0/50/100` dipetakan ke `INVALID/UNCERTAIN/VALID`, `confidence` = probabilitas kelas terprediksi. Status selalu terikat pada `(vendor_id, category)` karena `keyword` berasal dari kategori.
- Kandidat Google Places tanpa atribut teks inti memakai aturan deterministik `external-rule-v1`: `VALID` hanya jika `business_status == "OPERATIONAL"` dan kategori cocok dengan `types`/nama; selain itu `UNCERTAIN` (confidence `0.5`).
- `app/services/ranking_service.py`: implementasi rumus docs/02 §2.2 hanya dengan bobot resmi `distance 0.40`, `rating 0.30`, `review_count 0.30`:
  - `S_dist = clamp(1 - d_km / d_max)`; jarak diambil dari `distance_km`/`jarak` atau dihitung Haversine (`app/utils/distance.py`) bila koordinat user & vendor tersedia; tanpa jarak skor `0.0`.
  - `R_bayes` memakai kalibrasi artefak `C=4.7084`, `m=11.0` (fallback `C=4.0`, `m=10.0` bila artefak tidak termuat); `review=None` memakai `R=C`, `review_count=None` memakai `v=0`.
  - `S_reviews = ln(1+v) / ln(1+v_max)` dengan `v_max` = maksimum `review_count` pada himpunan kandidat; di-clamp `[0,1]`.
  - Tie-break deterministik: skor desc, jarak asc, `review_count` desc, `vendor_id` asc. `top_k` dibatasi `1..3`.
  - Cosine similarity CBF (`content_similarity`) dihitung dari `vectorizer` + `tfidf_matrix` artefak dan hanya dilampirkan sebagai metadata `score_breakdown.content_similarity` bila `query_text` diberikan; ia tidak mengubah skor/urutan karena kontrak bobot tidak memiliki komponen konten.
  - `freeze_recommendations` memotong ke `top_k <= 3` dan menyimpan `(vendor_id, rank, ranking_score)`; `validate_ranking_invariant` menolak perubahan urutan/skor setelah enrichment.
- API: `GET /api/v1/models` (status & versi artefak, tanpa akses MongoDB) dan `GET /api/v1/health` kini memuat `models.curation_loaded` / `models.ranking_loaded`. Router didaftarkan di `app/main.py`, lifespan memuat model.
- `app/schemas/curation.py` + export `app/schemas/__init__.py`: `CurationFeatureInput` dan `CurationResult`.
- `requirements.txt`: `scikit-learn==1.6.1` disamakan dengan versi pembuat artefak (sebelumnya `>=1.5.0`).
- Test baru: `tests/test_model_loader.py`, `tests/test_curation.py`, `tests/test_ranking.py` (total 75 test lulus di lingkungan lokal dengan scikit-learn 1.10).

### Catatan / Belum Diverifikasi
- Prediksi artefak diuji dengan scikit-learn 1.10 lokal (berjalan, tetapi memunculkan `InconsistentVersionWarning`); requirement dipin ke 1.6.1 agar sesuai artefak.
- `/api/v1/models` belum membaca koleksi `model_registry` (hanya metadata artefak) agar tetap berfungsi saat MongoDB tidak terjangkau; sinkronisasi registry dapat ditambahkan di tahap orkestrasi.
- MongoDB Atlas masih belum dapat dijangkau dari mesin ini, sehingga belum ada verifikasi end-to-end dengan data MongoDB live.

## 2026-12-17 - Tahap 03: Workflow LangGraph, Retrieval, Ranking Freeze & Endpoint Rekomendasi

### Ringkasan Perubahan
- `app/graph/state.py`: `ProcurementState` sesuai docs/03 (request, retrieval, curation, ranking, enrichment, output, errors, execution_trace) + field aditif `synthesis_metadata` untuk melacak asal explanation.
- `app/graph/deps.py`: `GraphDependencies` di-inject lewat `config["configurable"]["deps"]`; default produksi memakai repository MongoDB, service Model 1/2, dan embedder FastEmbed. Provider eksternal (discovery, business/product/shipping enrichment, synthesis) opsional agar mudah di-mock dan diganti di tahap berikutnya.
- `app/services/retrieval_service.py`: `$vectorSearch` + filter radius Haversine (`distance_km` dihitung dari koordinat user), relax filter keyword bila hasil kosong, fallback `$geoNear` bila embedding/vector search gagal (tercatat di `retrieval_metadata`), normalisasi `VendorSchema` (GeoJSON `[lon, lat]`), dan deduplikasi berdasarkan `vendor_id`/`place_id` (internal menang atas eksternal).
- `app/graph/nodes/validation.py`: validasi `UserRequestSchema`, pembuatan `request_id`, inisialisasi trace; request invalid langsung ke `build_response` (`validation_error`).
- `app/graph/nodes/retrieval.py`: `retrieve_internal_vendors` dan `normalize_candidates`. Kegagalan MongoDB dicatat sebagai `processing_error` dan graph menuju `build_response` tanpa ranking.
- `app/graph/nodes/curation.py`: `curate_vendors` menjalankan Model 1 hanya untuk pasangan `(vendor_id, category)` baru; hasil lama di-cache di state sehingga loop fallback tidak mengevaluasi ulang vendor internal. Hanya `VALID` yang masuk `valid_vendors`; hasil baru di-upsert ke `vendor_curation` (kegagalan simpan dicatat, tidak membatalkan rekomendasi).
- `app/graph/nodes/discovery.py`: `discover_external_vendors` memanggil provider Google Places satu kali saat `valid_count < top_k`; provider belum dikonfigurasi/gagal menghasilkan daftar kosong dengan metadata + error non-kritis, `fallback_executed=True`.
- `app/graph/nodes/ranking.py`: `rank_vendors` (Model 2 pada `valid_vendors`, metadata cosine similarity CBF) dan `freeze_recommendations` (potong ke `top_k <= 3`, kunci `rank` + `ranking_score`). `RankingService.model_version` ditambahkan; `freeze_recommendations` kini menerima objek maupun dict.
- `app/utils/concurrency.py`: `run_bounded_task` (semaphore + timeout per task) sesuai docs/04 §2.
- `app/graph/nodes/enrichment.py`: Stage A Business + Product paralel per vendor di bawah semaphore/timeout; Stage B Shipping setelah Stage A dan mengevaluasi tiap vendor independen; `validate_enrichment` memvalidasi Pydantic semua hasil dan memanggil `validate_ranking_invariant`. Provider belum dikonfigurasi menghasilkan status eksplisit `unavailable`/`skipped` (tidak mengarang harga/berat/ongkos kirim).
- `app/graph/nodes/synthesis.py`: memanggil provider LLM dengan salinan read-only payload; bila belum dikonfigurasi/gagal, memakai explanation deterministik (bahasa `id`/`en`) dan `partial_success`. LLM tidak pernah mengubah urutan/skor.
- `app/graph/nodes/response.py`: `build_response` menyusun `RecommendationResponseSchema`, menentukan `success`/`partial_success`/`no_recommendation`/`validation_error`/`processing_error`, dan menyimpan hasil ke `recommendation_logs` (kegagalan simpan log tidak menghilangkan respons).
- `app/graph/edges.py`: `route_after_validation`, `route_after_retrieval`, `route_after_curation` sesuai aturan post-curation sufficiency docs/03 §4.1.
- `app/graph/builder.py` + `app/graph/runner.py`: `StateGraph` lengkap 12 node dengan loop fallback satu kali; `run_recommendation(request, request_id=..., deps=...)` untuk eksekusi async.
- `app/api/recommendation.py` + registrasi di `app/main.py`:
  - `POST /api/v1/recommend` (sync-first, `UserRequestSchema`, 422 untuk payload invalid, 500 `processing_error` untuk kegagalan kritis, 200 untuk `success`/`partial_success`/`no_recommendation`).
  - `GET /api/v1/recommend/{request_id}` (200 hasil tersimpan, 202 `processing`, 404 tidak ditemukan, 500 untuk status gagal).
- `app/schemas/vendor.py`: field metadata opsional `business_status` dan `types` untuk kandidat Google Places (dipakai aturan `external-rule-v1`).
- `app/services/curation_service.py`: `curation_feature_from_vendor` tidak lagi memaksa `keyword` dari kategori untuk kandidat `google_places`, sehingga kandidat tanpa teks inti benar-benar memakai `external-rule-v1`.
- Test baru: `tests/test_retrieval.py`, `tests/test_graph.py`, `tests/test_api_recommendation.py`. Total 97 test lulus.

### Catatan / Belum Diverifikasi
- Provider nyata Google Places discovery, website/product enrichment (ddgs/httpx/trafilatura + LLM), shipping adapter, dan LLM synthesis belum diimplementasikan pada tahap ini; graph memakai status `unavailable`/`skipped` + explanation deterministik sampai provider diinjeksi (tahap berikutnya sesuai docs/04).
- `POST /api/v1/recommend` sudah tersambung ke graph dan repository nyata, tetapi belum diuji end-to-end dengan MongoDB Atlas live karena cluster masih tidak terjangkau dari mesin ini.
- `pytest-asyncio` dan `langgraph` sebelumnya belum terpasang di lingkungan lokal; sudah dipasang untuk menjalankan test (`requirements.txt` sudah mencantumkan keduanya).
- `/api/v1/health` belum menambahkan status koneksi MongoDB; endpoint `/api/v1/models` masih metadata artefak.

### Verifikasi Live Atlas (lanjutan)
- `ping` sempat berhasil dan database `procurement_recommender` berisi 120 vendor dengan `embedding` 384 dimensi; search index `vendor_vector_index` berstatus `READY`. Koleksi lain belum ada sebelum run.
- Percobaan `POST /api/v1/recommend` live pertama (`request_id` `b6cd620b-8f6d-4d95-9ad0-9dad7f4500ce`) mengembalikan HTTP 500 `processing_error` karena dua bug: (1) `.env` punya typo `EMBEDDING_MODEL` tanpa akhiran `-2`, (2) PyMongo 4.20.3 membuat `AsyncCollection.aggregate` coroutine sehingga `cursor.to_list()` gagal. Keduanya sudah diperbaiki: baris `.env` dikoreksi ke nama model lengkap dan `aggregate_to_list` ditambahkan di `app/database/repositories/base.py` serta dipakai di `VendorRepository.find_nearby` dan `vector_search`.
- Ditambahkan regression test `test_vendor_aggregate_supports_coroutine_aggregate_pymongo_4_20`; seluruh test kini 98 lulus.
- Percobaan live ulang setelah perbaikan belum berhasil karena koneksi TLS ke ketiga host shard Atlas di-reset (`ConnectionResetError [WinError 10054]` / `SSL handshake failed [WinError 64]`). TCP ke port 27017 tersambung, tetapi TLS ditutup sebelum handshake selesai; percobaan berulang melalui PyMongo dan socket TLS langsung menunjukkan gejala yang sama. Jadi verifikasi end-to-end live terhadap Atlas masih tertunda karena gangguan jaringan/Atlas, bukan karena error aplikasi yang terlihat.

## 2026-12-17 - Tahap 04: Tools Enrichment, Shipping, dan Penyelesaian Cap Tahap 04

### Ringkasan Perubahan
- `app/graph/nodes/enrichment.py`: timeout Stage A/B kini diambil dari `Settings` (`ENRICHMENT_TOTAL_BUDGET_SEC`, `PLACES_TIMEOUT_SEC`, `WEB_SEARCH_FETCH_TIMEOUT_SEC`, `LLM_EXTRACTION_TIMEOUT_SEC`, `SHIPPING_TIMEOUT_SEC`) alih-alih konstanta tetap. Ditambahkan total budget tahap enrichment (docs/04 §2): Stage A dibatasi `asyncio.wait(tasks, timeout=budget)`, sisa task dibatalkan dan menjadi status eksplisit `TIMEOUT`; Stage B memakai sisa deadline yang sama dan melewati vendor dengan alasan `ENRICHMENT_BUDGET_EXCEEDED` bila budget habis. Metadata `enrichment_metadata.budget` mencatat `total_budget_sec`, `deadline_epoch`, dan durasi.
- `app/tools/places_tool.py`: `ESSENTIAL_FIELD_MASK` ditambah `places.businessStatus`, `places.types`, `places.primaryTypeDisplayName` agar kandidat eksternal & aturan `external-rule-v1` mendapat status operasional dan tipe toko (sebelumnya field ini tidak pernah dikirim API).
- `scripts/build_district_code_mapping.py` + `data/district_code_mapping.json`: tabel referensi 7.285 kecamatan (kode 6 digit dari sumber terbuka wilayah.id) untuk `DistrictTool`; `_lookup_code` tetap `unmapped` bila kecamatan tidak ada di tabel (tidak mengarang kode).
- `.env` proyek disalin dari `D:\ASAH\Capstone\agentic\envv.env` (tidak di-commit; `.gitignore` sudah memuat `.env` dan `.venv/`).
- Test baru `tests/test_enrichment_budget.py` (budget total, timeout Settings, field mask Places, mapping kecamatan).

### Catatan / Belum Diverifikasi
- Panggilan live Google Places, Nominatim, api.co.id, website fetch, dan LLM belum diverifikasi dari mesin ini; seluruh verifikasi memakai mock/unit test.
- `place_to_vendor_candidate` tetap mengisi `keyword` dari kategori sehingga `external-rule-v1` praktis hanya aktif bila kandidat eksternal datang tanpa teks kategori; perilaku ini dipertahankan agar kompatibel dengan test yang ada.

## 2026-12-17 - Tahap 05: Endpoint Tambahan, Health DB, Dockerfile, README, Verifikasi

### Ringkasan Perubahan
- `app/api/vendors.py` (baru): `GET /api/v1/vendors/{vendor_id}` mengembalikan profil vendor tervalidasi `VendorSchema` (tanpa `embedding`/`embedding_text`) + riwayat kurasi + cache enrichment yang masih berlaku; 404 bila tidak ada, 503 bila MongoDB gagal, 500 bila dokumen tidak valid.
- `app/api/shipping.py` (baru): `POST /api/v1/shipping/quote` untuk satu vendor (internal/testing), memakai `ShippingService` dengan adapter api.co.id hanya bila `SHIPPING_API_KEY` terisi dan provider bukan `none`; respons `ShippingResponseSchema`.
- `app/database/repositories/{curation,enrichment}_repository.py`: ditambah `list_by_vendor` (enrichment memfilter `expires_at`).
- `app/api/health.py`: `GET /api/v1/health` kini menyertakan `database` (`connected`, `status`, `database`, `reason` opsional) dengan ping MongoDB timeout 1,5 detik; kegagalan DB tidak membuat endpoint health gagal.
- `app/main.py`: registrasi router `vendors` dan `shipping`.
- `Dockerfile` + `.dockerignore` + `README.md` (root): image `python:3.11-slim`, uvicorn port `7860`, dokumentasi struktur, env, endpoint, test, deployment.
- Test baru `tests/test_api_vendors_shipping.py` (profil vendor, cache kedaluwarsa, quote shipping, validasi 422/404, health database).
- Verifikasi lokal: `.venv\Scripts\python -m pytest -q` → **146 passed**.

### Catatan / Belum Diverifikasi
- `/api/v1/models` masih membaca metadata artefak `.joblib`, belum koleksi `model_registry` (disengaja agar tetap jalan saat MongoDB tidak terjangkau).
- End-to-end live dengan MongoDB Atlas, OpenRouter, Google Places, Nominatim, api.co.id, dan fastembed belum dapat diuji karena akses jaringan/kredensial dari lingkungan ini; docker build juga belum dijalankan.
- `requirements.txt` belum menyertakan `pandas` (dibutuhkan `model_loader` saat memuat artefak scikit-learn yang dilatih dengan DataFrame); lingkungan `.venv` lokal sudah memasang pandas 3.1.2 agar artefak dapat dimuat. Perlu diputuskan apakah ditambahkan ke requirements/deployment.

## 2026-12-17 - Verifikasi Live End-to-End (Atlas, api.co.id, Nominatim, Places, OpenRouter, FastEmbed)

### Perbaikan dari Temuan Uji Live
- `app/tools/district_tool.py`: Nominatim nyata mengembalikan kelurahan di `village` (mis. `Ketabang`) dan kecamatan di `municipality` (mis. `Genteng`). Sebelumnya hanya `village` yang dicari ke tabel sehingga hasil `unmapped`. Kini `district_name` tetap mengikuti urutan lama, tetapi lookup mencoba kandidat berurutan dengan `municipality` didahulukan; hanya kode yang ada di tabel yang dipakai (`matched_district_name` ditambahkan ke payload).
- `app/tools/shipping_adapter.py`: api.co.id Courier v2 mengabaikan body JSON pada GET dan membalas HTTP 400; parameter kini dikirim sebagai query string (`params`). Test adaptor dan `docs/04` disesuaikan.
- `app/services/shipping_service.py`: `request_id=None` tidak lagi menimpa `request_id` pada payload adapter.
- `.env`: `LLM_MODEL` yang sebelumnya `z-ai/glm-latest:free` (ditolak OpenRouter: bukan model ID valid) diganti `z-ai/glm-5.3:free`; ditambah `LLM_EXTRACTION_TIMEOUT_SEC=35`, `ENRICHMENT_TOTAL_BUDGET_SEC=60`, `WEB_SEARCH_FETCH_TIMEOUT_SEC=15` karena model reasoning memerlukan ~20–26 detik untuk structured output.
- Test baru: `test_district_tool_falls_back_from_kelurahan_to_kecamatan`; total **147 passed**.

### Hasil Verifikasi Live
- `GET /api/v1/health` → 200, `database.connected=true` (`procurement_recommender`), model curation & ranking termuat.
- `GET /api/v1/vendors/VND-46668936` → 200 berisi dokumen asli Atlas (nama "Aisyah Sarung Premium"); ID tidak ada → 404; `embedding` tidak dikembalikan.
- `POST /api/v1/shipping/quote` (vendor di atas, tujuan Surabaya) → 200 `status=available`, 19 tarif nyata dari api.co.id (termurah Sicepat HALU Rp9.100); panggilan kedua mengembalikan `quote_id` sama dari cache `shipping_quotes` di Atlas. Dokumen cache baru (1) tersimpan di koleksi `shipping_quotes`.
- MongoDB Atlas: 120 vendor, koleksi `shipping_quotes` baru berisi 1 dokumen; `recommendation_logs` tetap 1.
- Atlas Vector Search + FastEmbed: query "sarung premium" → vektor 384 dim, 3 kandidat internal teratas (skor cosine 0.7226/0.6937/0.6924). Model 1 live memberi `VALID` (confidence 0.6907).
- Google Places `places:searchText` → 200, 1 hasil `OPERATIONAL`.
- OpenRouter: model `z-ai/glm-5.3:free` → 200; `ProductExtractor` structured output berhasil mengekstrak harga 85000 & berat 250 g (26 detik).
- Nominatim reverse geocode → 200 (kadang ~10 detik; percobaan pertama shipping sempat timeout 8 detik lalu berhasil pada percobaan berikutnya).

### Belum Diverifikasi / Catatan
- `POST /api/v1/recommend` live tidak dijalankan agar tidak menambah dokumen ke koleksi produksi (`recommendation_logs`, `vendor_curation`, `vendor_enrichment`); integrasi komponennya diuji terpisah secara read-only.
- WebsiteTool (ddgs + fetch halaman nyata) tidak diuji live terhadap situs vendor.
- Docker build belum dijalankan.

## 2026-12-17 - Verifikasi Lanjutan: E2E Recommendation, WebsiteTool, Docker

### Perubahan Konfigurasi / Kode
- `app/config.py` + `app/graph/deps.py` + `.env.example`: setting opsional `SYNTHESIS_MODEL` (kosong = ikut `LLM_MODEL`). `LLM_MODEL=z-ai/glm-5.3:free` tetap dipakai untuk ekstraksi produk (26 dtk), sedangkan sintesis memakai `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` (26 dtk) karena model pertama butuh ~81 dtk untuk sintesis.
- `.env`: `REQUEST_TIMEOUT_SEC=60`; `SYNTHESIS_MODEL` ditambahkan.
- `Dockerfile`: `ARG PIP_INDEX_URL` / `PIP_TRUSTED_HOST` (default PyPI resmi) agar build bisa memakai mirror saat PyPI lambat.
- Total test tetap **147 passed**.

### 1. End-to-End `POST /api/v1/recommend`
- Pengujian memakai database terpisah `procurement_recommender_e2e_test` di cluster Atlas yang sama: 120 dokumen `vendors` disalin, indeks standar + `vendor_vector_index` dibuat lewat `scripts/init_mongodb_indexes.py`, server dijalankan di port 7861 dengan `MONGODB_DB_NAME=procurement_recommender_e2e_test`.
- Request: `category=sarung`, `keyword=sarung`, `quantity=2`, lokasi `(-7.2575, 112.7521)`, radius 15 km, `top_k=3`, shipping aktif (1.500 g, Rp200.000), bahasa `id`.
- Hasil (HTTP 200, 36 dtk, `request_id=24341639-7e0c-4350-b213-88f8c40972cc`): `status=partial_success`, 3 rekomendasi internal:
  1. `VND-FB36CAEF` Surya Baru — skor 0.901843
  2. `VND-91D65687` Grosir Sarung Murah Mili rezeki — skor 0.890731
  3. `VND-680ACA32` Toko Sarung Donggala Abdillah — skor 0.840409
- Retrieval `vector_search` 30 kandidat; curation Model 1: 25 VALID, 3 UNCERTAIN, 2 INVALID, disimpan ke `vendor_curation`; ranking dibekukan (`frozen=true`, invariant lolos); discovery tidak dipanggil. Enrichment: business sukses (district code 357812/357806/357807), product `partially_matched` (Surya Baru, harga/berat null) dan `not_found` (dua lainnya), shipping `available` (19 tarif). `status=partial_success` karena data produk tidak lengkap, `error_count=0`.
- Sintesis memakai LLM nyata (`synthesis.source=llm`) dan menjelaskan urutan, jarak, serta keterbatasan data; `GET /api/v1/recommend/{id}` mengembalikan hasil yang sama dari log.
- `GET /recommend/{id}` dan koleksi uji (`recommendation_logs` 3, `vendor_curation` 33, `vendor_enrichment` 19, `shipping_quotes` 4) berfungsi. Database uji sudah dihapus; database produksi tidak berubah (`vendors` 120, `recommendation_logs` 1, `shipping_quotes` 1).
- Catatan: bila indeks `vendor_vector_index` belum ada di suatu database, `$vectorSearch` mengembalikan 0 dokumen tanpa error sehingga graph diam-diam memakai discovery Google Places; pastikan `scripts/init_mongodb_indexes.py` dijalankan di database baru.

### 2. WebsiteTool Live
- Fetch langsung berhasil (HTTP 200) untuk 4 homepage: `suryabaru.id`, `grosirsarungwadimordisurabaya.wordpress.com`, `tokosarungssbsurabaya.framer.website`, `sarung.org` (0,5–0,8 dtk, 606–3.243 karakter, tanpa harga eksplisit di homepage).
- Gagal/konten kosong: `business.google.com/website/sarung-murah-grosir//` → HTTP 404; `shopee.co.id/hssbatik` dan `tiktok.com/@waroengsarungg` → HTTP 200 tetapi hanya shell JS 41 dan 14 karakter.
- Ekstraksi LLM atas teks nyata `suryabaru.id` → `partially_matched`, `unit_price=null`, `weight_per_unit_gram=null`, `missing_fields` eksplisit (harga, stok, berat, dll.); tidak ada angka yang dikarang.
- Fallback pencarian web (`ddgs`/`duckduckgo-search`) belum andal: `duckduckgo-search` mengembalikan hasil tidak relevan, `ddgs` mengembalikan URL relatif `/go/v1/...` yang ditolak SSRF guard. Tidak diubah; dicatat sebagai keterbatasan.

### 3. Docker
- `docker build -t procurement-recommender:test .` berhasil (exit 0) memakai `--build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple --build-arg PIP_TRUSTED_HOST=mirrors.aliyun.com`; percobaan pertama dengan PyPI default macet saat mengunduh wheel. Ukuran image 1,16 GB.
- Container dijalankan dengan `--env-file .env -p 7860:7860`; `GET /api/v1/health` → 200, `database.connected=true` ke Atlas, model curation & ranking termuat; `GET /api/v1/vendors/VND-46668936` → 200. `.env` tidak ada di dalam image. `pandas 3.1.2`, `scikit-learn 1.6.1`, `fastembed 0.10.0`, `onnxruntime 1.32.0` terpasang. Container uji sudah dihentikan dan dihapus.
- Docker Desktop engine dinyalakan dari kondisi mati untuk pengujian ini.

## 2026-12-18 - Penyesuaian Hugging Face Gradio SDK dan Perbaikan Mapping District

### Perubahan
- `app/tools/district_tool.py`: `_load_mapping_file` membaca JSON dengan `encoding="utf-8-sig"` agar `data/district_code_mapping.json` yang ber-BOM UTF-8 dapat dimuat; lookup tetap `unmapped` untuk wilayah yang tidak ada di tabel (tidak menebak kode).
- `README.md`: metadata Gradio SDK di awal file (`sdk: gradio`, `app_file: app.py`) menggantikan metadata/Docker; dokumentasi lokal, endpoint aktual, pemisahan requirements, dan deployment Space diperbarui.
- `app.py`: entrypoint root baru yang me-mount halaman status Gradio di `/` di atas FastAPI dan menjalankan Uvicorn `0.0.0.0:7860` saat dieksekusi sebagai `__main__`.
- `requirements.txt`: dependensi runtime/Space saja, ditambah `gradio>=5.0.0,<7.0.0` dan `certifi`; dependensi test dipindahkan ke `requirements-dev.txt` (`-r requirements.txt`, pytest, pytest-asyncio, mongomock).
- `Dockerfile` dan `.dockerignore` dihapus karena Space memakai Gradio SDK.
- `docs/00-architecture-and-boundaries.md` dan `docs/05-api-testing-and-deployment.md`: contoh deployment disesuaikan ke Gradio SDK, bukan Docker.
- `tests/test_app_entrypoint.py`: test metadata README, file root, pemisahan requirements, dan mount Gradio yang tidak menutupi route FastAPI.

### Verifikasi
- Awal: `145 passed, 2 failed` pada `tests/test_enrichment_budget.py` karena BOM mapping.
- Setelah perbaikan loader: `python -m pytest tests/test_enrichment_budget.py tests/test_app_entrypoint.py -q` -> 11 passed.
- Suite penuh: `python -m pytest -q` -> **151 passed** (2 warning lingkungan).
- Smoke test server nyata `python app.py` (Gradio 6.34.0 lokal): `/` -> 200 `text/html`; `/api/v1/models` -> 200 JSON; daftar `/api/v1/*` di OpenAPI tetap utuh (health, models, recommend, recommend/{request_id}, vendors/{vendor_id}, shipping/quote).

### Belum Dikerjakan / Belum Diverifikasi
- Token service `ORCHESTRATOR_SERVICE_TOKEN`, route kanonik `/api/v1/recommendations`, `/api/v1/shipping/quotes`, `/health` root, proteksi route legacy, dan konsolidasi satu penulis `recommendation_logs` masih masuk Tahap 2 rencana (belum diimplementasikan).
- Space target `https://huggingface.co/spaces/khoerunnisautami/vendor-procurement` belum di-push, dibangun, atau diverifikasi live; rahasia dan database khusus Space belum dikonfigurasi.

## 2026-12-18 - Tahap 2 Orchestrator: Auth, Route Kanonik, dan Single Writer

### Perubahan Kode
- `app/config.py`: tambah `orchestrator_service_token` bertipe `SecretStr`, `enable_legacy_routes=False`, dan `expose_api_docs=False`.
- `app/api/auth.py`: dependency Bearer token constant-time, perbandingan terhadap setting dari `app.state.settings`, respons `401` seragam `{"detail":"Not authenticated"}` dengan `WWW-Authenticate: Bearer`; secret kosong gagal tertutup.
- `app/main.py`: `create_app(settings)` eksplisit, middleware validasi `X-Request-ID` (`[A-Za-z0-9._-]{8,64}`, selain itu UUID), dokumentasi `/docs`, `/redoc`, `/openapi.json` tertutup default termasuk saat Gradio di-mount di `/`, serta registrasi route legacy hanya bila flag aktif.
- `app/api/recommendation.py`, `app/api/shipping.py`, `app/api/vendors.py`, `app/api/models.py`, `app/api/health.py`: route kanonik dan router legacy terpisah, semuanya ber-Bearer token; `/health` publik minimal persis `{"status":"ok"}` dan `/api/v1/health` terproteksi.
- `app/services/recommendation_service.py`: `RecommendationService` menjadi satu-satunya penulis `recommendation_logs` (satu create `processing`, satu update terminal, kegagalan log tidak memicu retry tulis ganda dan tidak mengubah respons utama), membaca log untuk GET, dan menyanitasi error runner menjadi `processing_error` generik.
- `app/graph/runner.py`: `RecommendationRunResult` membawa `execution_trace`; `run_recommendation_with_trace` dipakai service dan `run_recommendation` tetap tersedia sebagai pembungkus respons.
- `app/graph/nodes/response.py` dan `app/graph/deps.py`: dependency serta operasi tulis `recommendation_logs` dihapus dari graph; node hanya membangun response.
- `.env.example`, `README.md`, `docs/05-api-testing-and-deployment.md`: dokumentasi auth, route kanonik, flag legacy/docs, single writer, dan batas scope orchestrator diperbarui.
- Test disesuaikan ke `create_app(Settings)` dan ditambah `tests/test_phase2_security.py`; `tests/conftest.py` menyediakan fixture `api_settings`, `api_app`, dan `auth_headers`.

### Verifikasi
- Test terarah: `python -m pytest tests/test_phase2_security.py tests/test_api_recommendation.py tests/test_api_vendors_shipping.py tests/test_foundation.py tests/test_model_loader.py tests/test_app_entrypoint.py tests/test_graph.py -q` -> **49 passed**.
- Suite penuh: `python -m pytest -q` -> **168 passed** (2 warning lingkungan `urllib3` SOCKS dan coroutine provider yang tidak di-await; bukan kegagalan test).
- Smoke test proses nyata `python app.py` di port `7860` dengan token sementara melalui environment: `/` 200 `text/html`; `/health` 200 `{"status":"ok"}` dengan header `X-Request-ID`; `GET /api/v1/models` tanpa token 401 seragam dan dengan Bearer 200; `/api/v1/health` dengan token 200; `/docs`, `/docs/oauth2-redirect`, `/redoc`, `/openapi.json` 404; seluruh alias legacy 404; validasi payload route rekomendasi kanonik 422; POST kanonik tanpa token 401. Proses dihentikan setelah smoke test.
- Smoke test menemukan `/openapi.json` milik mount Gradio sempat terbuka saat docs FastAPI dimatikan; middleware aplikasi kini memblokir path docs sebelum request mencapai mount Gradio dan test regresi ditambahkan.

### Belum Dikerjakan / Eksternal
- Tidak ada push, deploy live, atau perubahan pada Space target.
- `.env` lokal dan Hugging Face Secrets belum diisi field Tahap 2; database Atlas khusus Space dan kredensial deployment belum diprovisikan.
- Gateway, autentikasi pengguna akhir, CORS publik, dan riwayat pengguna tetap di luar scope repo orchestrator ini.

## 2026-12-19 - Selaraskan Kurasi dengan `classify_vendors` & Ranking Hybrid CBF

### Perubahan Kode
- `app/services/curation_service.py`: guardrail deterministik data engineering (nama kosong, toko tutup permanen, radius maksimum default 36 km, `BLACKLIST_PATTERN`, keyword `handuk`/`sarung`/`kardus`), normalisasi teks `normalize_text_for_ml`, template `produk <kw> tipe <tipe> nama <nama>`, prediksi Model 1 per keyword dengan skor tertinggi 0.0/0.5/1.0, serta `keakuratan`/`alasan_evaluasi`/`matched_keyword`.
- `app/schemas/curation.py`, `app/database/repositories/curation_repository.py`, `app/graph/nodes/curation.py`: field audit kurasi baru, perhitungan jarak efektif terhadap lokasi user, penerusan radius request (default 36 km), dan persistensi hasil evaluasi.
- `app/services/ranking_service.py`: mode Hybrid CBF saat `query_text` tersedia (70% bobot pengguna + 30% relevansi teks TF-IDF, komponen jarak log/Bayes/log ulasan, penalti blacklist artefak) sehingga model CBF menentukan urutan; fallback deterministik ke bobot dasar bila artefak tidak termuat.
- `docs/02-ml-models-spec.md`: kontrak guardrail kurasi dan formula Hybrid CBF diperbarui.
- `tests/test_curation.py`, `tests/test_ranking.py`, `tests/test_graph.py`: test guardrail, multi-keyword, metadata audit, perubahan urutan oleh CBF, fallback, dan kandidat eksternal.

### Verifikasi
- `python -m pytest -q` -> **191 passed, 2 warnings** (warning lingkungan).
- Live `POST /api/v1/recommendations` (DB uji `procurement_recommender_ngrok_test`, `127.0.0.1:7860`) -> HTTP 200 `partial_success`, 49,1 dtk, `request_id=a7438815-bb46-4c81-8e30-bea882fb2c98`; peringkat CBF: `Sarung jempol` (0.670642), `Grosir sarung` (0.609705), `Sarung murah surabaya` (0.591609).
- `GET /api/v1/recommendations/{request_id}` -> HTTP 200, respons identik dengan POST.
- Database produksi tidak disentuh.
