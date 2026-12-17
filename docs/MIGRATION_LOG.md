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
