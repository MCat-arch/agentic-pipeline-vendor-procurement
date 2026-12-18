# 06 - Checklist Deploy Space dan Integrasi Main Backend

Dokumen ini adalah checklist eksekusi dari kondisi repo saat ini sampai Orchestrator live di Hugging Face Space dan main backend berhasil meminta rekomendasi vendor.

## Ringkasan Urutan Kritis

1. Siapkan database MongoDB Atlas khusus Space dan seed data dari mesin lokal.
2. Simpan seluruh Secrets dan Variables di Hugging Face Space.
3. Commit perubahan Tahap 2, lalu push/deploy ke Space Gradio SDK.
4. Jalankan acceptance test live dari luar Space.
5. Hubungkan main backend ke endpoint kanonik dan uji end-to-end.

Langkah 1 dan 2 dapat dikerjakan paralel. Langkah 3 menunggu keduanya. Langkah 4 dan 5 adalah gate sebelum trafik pengguna dibuka.

## Status Baseline Saat Ini

- [x] Implementasi Tahap 2 selesai: Bearer auth, route kanonik, `/health` publik minimal, proteksi `/api/v1/*`, flag legacy, flag docs, validasi `X-Request-ID`, dan satu penulis `recommendation_logs`.
- [x] `python -m pytest -q` lulus: 168 passed, 2 warning lingkungan.
- [x] Smoke test lokal `python app.py` lulus, termasuk penutupan `/openapi.json` saat Gradio di-mount.
- [ ] Perubahan Tahap 2 belum di-commit dan belum di-push ke Space.
- [ ] Database Atlas khusus Space belum diprovisikan dan di-seed.
- [ ] Secrets Space belum diisi.
- [ ] Space belum diverifikasi live.
- [ ] Main backend belum diarahkan ke URL Space dan token service.

## Gate Awal Sebelum Eksekusi

- [ ] Pastikan akun/organisasi Hugging Face berhak membuat atau menjalankan Space Gradio dengan compute yang dipakai. Cek paket aktif dan biaya di dashboard sebelum push.
- [ ] Verifikasi Space target: `https://huggingface.co/spaces/khoerunnisautami/vendor-procurement` (atau Space baru yang disepakati).
- [ ] Tentukan database target: cluster Free/M0 khusus di project Atlas baru (pilihan utama) atau fallback database logis `procurement_recommender_space` di cluster M0 yang ada setelah dicek kuota, jaringan, dan dampaknya ke produksi.
- [ ] Tunjuk pemilik untuk tiga area: Orchestrator, Database/DevOps, dan Main Backend/Gateway.
- [ ] Siapkan password manager atau secret store tim untuk berbagi token service dan kredensial Atlas. Jangan memakai chat, issue, atau file repo untuk secret nyata.

## Tahap 1 - Commit dan Verifikasi Repo

- [ ] Periksa ulang `git status` dan commit seluruh perubahan Tahap 2, termasuk file baru:
  - [ ] `app.py`
  - [ ] `app/api/auth.py`
  - [ ] `app/services/recommendation_service.py`
  - [ ] perubahan `app/main.py`, `app/config.py`, `app/api/*`, `app/graph/*`
  - [ ] test baru/terubah, `requirements-dev.txt`, `.env.example`, dan dokumentasi
- [ ] Pastikan `.env` tidak ikut di-commit dan tidak ada secret di riwayat commit.
- [ ] Pastikan metadata Gradio tetap di baris paling awal `README.md`: `sdk: gradio`, `app_file: app.py`.
- [ ] Pastikan artefak model dan data referensi ikut tersedia di Space:
  - [ ] `models/curation/firaza_vendor_classifier.joblib`
  - [ ] `models/ranking-cbf/vendor_cbf_artifact.joblib`
  - [ ] `data/district_code_mapping.json`
- [ ] Jalankan ulang gate lokal sebelum push:
  - [ ] `python -m pytest -q` -> 168 passed, tanpa kegagalan.
  - [ ] `git diff --check` bersih.
  - [ ] Opsional: smoke lokal `python app.py` dengan token sementara.
- [ ] Pastikan `requirements.txt` hanya dependensi runtime/Space, tanpa pytest atau mongomock.

Kriteria lulus: commit siap deploy, test hijau, tidak ada `.env` atau secret nyata yang masuk repo.

## Tahap 2 - Provisioning Database Atlas Space

### 2.1 Buat database dan user

- [ ] Buat cluster Free/M0 khusus Space di project Atlas baru bila kuota akun memungkinkan. Bila tidak memungkinkan, gunakan fallback database logis `procurement_recommender_space` di cluster Free yang ada.
- [ ] Buat user aplikasi khusus Space, misalnya `space_orchestrator`, dengan role baca/tulis hanya untuk database `procurement_recommender_space`.
- [ ] Jangan memakai user admin cluster atau kredensial database produksi.
- [ ] Aktifkan TLS pada connection string dan simpan hanya di password manager atau HF Secrets.
- [ ] Atur akses jaringan Atlas sesuai kondisi:
  - [ ] Untuk Space gratis, egress IP dapat berubah. Jangan andalkan allowlist IP tetap tanpa mekanisme yang benar.
  - [ ] Bila memakai cluster khusus, evaluasi opsi akses jaringan paling sempit yang tersedia.
  - [ ] Bila memakai fallback cluster produksi, jangan memperluas allowlist produksi tanpa persetujuan pemilik database.
- [ ] Catat nama cluster, region, nama database, dan pemilik akses.

### 2.2 Seed dan indeks dari mesin lokal

Jalankan dari mesin lokal tepercaya dengan environment yang eksplisit menunjuk database Space. Jangan mengarahkan script ke database produksi.

- [ ] Siapkan environment sementara untuk `MONGODB_URI` Space dan `MONGODB_DB_NAME=procurement_recommender_space`.
- [ ] Jalankan `python scripts/init_mongodb_indexes.py` untuk database Space.
- [ ] Jalankan `python scripts/seed_mongodb_vectors.py` dengan dataset yang disetujui, target 120 vendor.
- [ ] Verifikasi di Atlas atau lewat script pemeriksaan bahwa:
  - [ ] Koleksi `vendors` berisi jumlah dokumen yang diharapkan.
  - [ ] Indeks `vendor_vector_index` ada dan statusnya `READY`.
  - [ ] Definisi vector index: path `embedding`, dimensi 384, similarity `cosine`, filter `keyword` dan `source`.
  - [ ] Indeks `2dsphere`, indeks unik, dan indeks lain yang diwajibkan aplikasi sudah ada.
  - [ ] Tidak ada data sensitif di luar dataset yang disetujui yang ikut ter-seed.
- [ ] Jalankan inisialisasi indeks sekali lagi untuk memastikan idempoten.
- [ ] Catat baseline jumlah dokumen per koleksi dan `dbStats` sebelum uji rekomendasi live.
- [ ] Ekspor data yang tidak dapat di-seed ulang sebelum uji yang berpotensi menghapus atau mengubah data.

Kriteria lulus: database Space terpisah dari produksi, vector index `READY`, data vendor dan indeks lengkap, baseline tercatat.

## Tahap 3 - Isi Secrets dan Variables Hugging Face Space

Buka **Space Settings -> Variables and secrets**. Jangan menaruh nilai rahasia di `README.md`, `.env.example`, atau file repo Space.

| Nama | Jenis | Nilai yang disarankan | Catatan |
| :--- | :--- | :--- | :--- |
| `ORCHESTRATOR_SERVICE_TOKEN` | Secret | Token acak minimal 32 byte, disimpan di password manager | Wajib. Token yang sama harus dikonfigurasi di main backend. Jangan pernah dikirim ke frontend. |
| `MONGODB_URI` | Secret | Connection string TLS user khusus database Space | Hanya berisi kredensial database Space, bukan produksi. |
| `MONGODB_DB_NAME` | Variable | `procurement_recommender_space` | Pastikan sama dengan database yang di-seed. |
| `ENABLE_LEGACY_ROUTES` | Variable | `false` | Biarkan nonaktif kecuali ada masa transisi yang disetujui. |
| `EXPOSE_API_DOCS` | Variable | `false` | Jangan aktifkan di Space produksi. |
| `APP_ENV` | Variable | `production` | Membedakan log runtime dari lokal/test. |
| `LOG_LEVEL` | Variable | `INFO` | Jangan gunakan debug verbose berisi payload sensitif di produksi. |
| `OPENROUTER_API_KEY` atau `LLM_API_KEY` | Secret | Kunci OpenRouter/LLM yang berlaku | Dipakai untuk ekstraksi produk dan sintesis penjelasan. |
| `LLM_MODEL`, `SYNTHESIS_MODEL` | Variable | Model yang sudah diuji di lingkungan Space | Pastikan model tersedia dan latency-nya sesuai batas waktu. |
| `EMBEDDING_PROVIDER` | Variable | `fastembed` | Embedding query lokal; pastikan model dapat diunduh saat startup atau tersedia di runtime. |
| `EMBEDDING_MODEL` | Variable | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Dimensi harus sesuai indeks Atlas 384. |
| `GOOGLE_PLACES_API_KEY` | Secret | Kunci Google Places yang berlaku | Opsional untuk discovery dan enrichment bisnis. |
| `SHIPPING_PROVIDER`, `SHIPPING_API_KEY`, `SHIPPING_BASE_URL` | Variable/Secret | Sesuai `.env.example` | Bila key kosong atau provider `none`, status shipping menjadi `skipped` sesuai kontrak. |
| `DISTRICT_CODE_MAPPING_PATH` | Variable | `data/district_code_mapping.json` | Pastikan file ada di Space. |
| `NOMINATIM_USER_AGENT` | Variable | User agent yang valid | Dipakai untuk geocoding wilayah. |

- [ ] Isi semua Secret di menu Secrets, bukan Variables biasa.
- [ ] Isi Variabel non-rahasia di menu Variables agar tidak tercampur dengan kredensial.
- [ ] Isi timeout dan budget (`REQUEST_TIMEOUT_SEC`, `ENRICHMENT_TOTAL_BUDGET_SEC`, dan lainnya) sesuai `.env.example` serta hasil uji latency.
- [ ] Simpan salinan token service di secret store main backend. Jangan mencetak token di terminal, log, tiket, atau chat.
- [ ] Pastikan `EXPOSE_API_DOCS=false` dan `ENABLE_LEGACY_ROUTES=false` sudah tersimpan sebelum Space dibuka untuk trafik.

Kriteria lulus: semua nama secret/variable yang dibutuhkan aplikasi ada di Space Settings, tidak ada file `.env` yang diunggah, dan token yang sama tersedia di secret store main backend.

## Tahap 4 - Push dan Deploy ke Space

- [ ] Verifikasi remote Space dan branch target. Bila belum ada remote, tambahkan remote Space yang disetujui kemudian push branch deploy.
- [ ] Push commit Tahap 2 ke Space.
- [ ] Pantau build dan startup log di Hugging Face Space:
  - [ ] Dependensi runtime terpasang dari `requirements.txt`.
  - [ ] Aplikasi mendengarkan port `7860`.
  - [ ] Model curation dan ranking berhasil dimuat.
  - [ ] Tidak ada error startup atau kebocoran secret di log.
- [ ] Uji cold start: setelah Space idle atau restart, ukur waktu sampai `/health` kembali 200.
- [ ] Jangan mengubah Space menjadi publik untuk trafik nyata sebelum Tahap 5 lulus.

Kriteria lulus: Space berstatus running, startup bersih, dan URL publik Space dapat diakses.

## Tahap 5 - Acceptance Test Live di Space

Gunakan URL Space aktual dan token dari secret store. Jangan menempelkan token ke dokumen atau chat. Contoh di PowerShell:

```powershell
$BASE = "https://<actual-space-subdomain>.hf.space"
$TOKEN = $env:ORCHESTRATOR_SERVICE_TOKEN

curl.exe -i "$BASE/"
curl.exe -i "$BASE/health"
curl.exe -i "$BASE/docs"
curl.exe -i "$BASE/redoc"
curl.exe -i "$BASE/openapi.json"
curl.exe -i "$BASE/api/v1/models"
curl.exe -i -H "Authorization: Bearer $TOKEN" "$BASE/api/v1/models"
curl.exe -i -H "Authorization: Bearer $TOKEN" "$BASE/api/v1/health"
```

### 5.1 Checklist endpoint publik dan proteksi

- [ ] `GET /` -> 200 `text/html` halaman status Gradio, tanpa data vendor atau token.
- [ ] `GET /health` -> 200, body persis `{"status":"ok"}`, ada header `X-Request-ID`, tanpa detail DB/model.
- [ ] `GET /docs`, `GET /redoc`, `GET /openapi.json` -> 404.
- [ ] `POST /api/v1/recommend`, `GET /api/v1/recommend/{id}`, `POST /api/v1/shipping/quote` -> 404 selama flag legacy false.
- [ ] `GET /api/v1/models` tanpa token -> 401 dengan body `{"detail":"Not authenticated"}` dan header `WWW-Authenticate: Bearer`.
- [ ] `GET /api/v1/models` dengan token salah -> 401 dengan bentuk respons yang sama.
- [ ] `GET /api/v1/models` dengan token benar -> 200, memuat status artefak curation dan ranking.
- [ ] `GET /api/v1/health` dengan token benar -> 200, `database.connected=true`, kedua model loaded.
- [ ] `X-Request-ID: live-check-12345` diteruskan ke response; nilai tidak aman seperti `bad id` diganti UUID.

### 5.2 Checklist endpoint data dan rekomendasi

Gunakan vendor ID nyata dari database Space. Uji tulis hanya di database Space dan catat baseline jumlah dokumen sebelum uji.

- [ ] `GET /api/v1/vendors/{vendor_id}` dengan token -> 200 untuk vendor yang ada, 404 untuk ID tidak ada, dan tidak mengembalikan field `embedding`.
- [ ] `POST /api/v1/shipping/quotes` dengan token dan payload valid -> 200 sesuai kontrak (`available` atau `skipped` dengan alasan), tidak ada angka tarif karangan.
- [ ] `POST /api/v1/recommendations` dengan token dan payload `UserRequestSchema` valid -> 200 dengan status `success`, `partial_success`, atau `no_recommendation` sesuai data.
- [ ] Respons rekomendasi memiliki `request_id` berbentuk UUID, jumlah rekomendasi maksimal 3, urutan dan skor konsisten, serta `request_id` tersebut berbeda dari `X-Request-ID` klien.
- [ ] `GET /api/v1/recommendations/{request_id}` dengan token -> 200 mengembalikan respons yang sama dengan hasil POST.
- [ ] `GET /api/v1/recommendations/{request_id}` untuk ID tidak ada -> 404.
- [ ] POST dengan payload tidak valid, misalnya total bobot tidak 1.0 atau `top_k > 3` -> 422 tanpa memanggil runner atau membuat log.
- [ ] Request tanpa token ke endpoint rekomendasi dan shipping tetap 401, bukan 422 atau 500.
- [ ] Periksa database Space: bertambah tepat satu dokumen `recommendation_logs` untuk satu POST, status terminal `completed` atau `failed` sesuai hasil, dan GET tidak menambah dokumen.
- [ ] Periksa database produksi: tidak ada perubahan jumlah dokumen akibat uji Space.
- [ ] Ukur latency POST rekomendasi. Catat bila mendekati atau melewati 30 detik.
- [ ] Periksa log Space dan respons error: token, URI database, dan detail exception internal tidak muncul.

Kriteria lulus: seluruh endpoint kanonik berfungsi dengan token, endpoint publik tetap minimal, docs dan legacy tertutup, satu request menghasilkan satu siklus log, dan database produksi tidak tersentuh.

## Tahap 6 - Integrasi Main Backend ke Orchestrator

Main backend adalah pemanggil server-to-server. Frontend pengguna tetap memanggil main backend, bukan langsung ke Space.

### 6.1 Konfigurasi main backend

- [ ] Simpan base URL Space di konfigurasi backend, misalnya `ORCHESTRATOR_BASE_URL=https://<actual-space-subdomain>.hf.space`.
- [ ] Simpan `ORCHESTRATOR_SERVICE_TOKEN` di secret store backend, bukan di source code, build frontend, atau bundle browser.
- [ ] Set timeout HTTP minimal 120 detik untuk request rekomendasi karena pipeline dapat berjalan puluhan detik.
- [ ] Set koneksi TLS normal dan verifikasi sertifikat.
- [ ] Jangan melakukan retry otomatis untuk `POST /api/v1/recommendations` tanpa idempotency key.
- [ ] Retry hanya untuk GET dengan backoff dan batas percobaan.
- [ ] Kirim `X-Request-ID` unik per request dari backend bila ingin korelasi log. Jangan memakai `X-Request-ID` sebagai `request_id` domain.
- [ ] Pastikan error 401 karena token salah tidak diteruskan sebagai error kredensial ke pengguna akhir.

### 6.2 Pemetaan endpoint

| Kebutuhan main backend | Method dan path Orchestrator | Status yang ditangani |
| :--- | :--- | :--- |
| Minta rekomendasi vendor | `POST /api/v1/recommendations` | 200 untuk `success`/`partial_success`/`no_recommendation`, 422 untuk payload atau `validation_error`, 500 untuk `processing_error`, 401 untuk token salah, 504/502 untuk timeout atau gateway |
| Ambil hasil berdasarkan ID | `GET /api/v1/recommendations/{request_id}` | 200 hasil, 202 masih `processing`, 404 tidak ada, 422 `validation_error`, 500 gagal |
| Lihat profil vendor | `GET /api/v1/vendors/{vendor_id}` | 200, 404, 503/500 database |
| Minta quote pengiriman | `POST /api/v1/shipping/quotes` | 200 sesuai status shipping, 404 vendor tidak ada, 422 payload tidak valid |
| Monitoring internal | `GET /api/v1/health` dengan token | 200 untuk diagnostik, jangan dipublikasikan ke frontend |
| Ambil metadata model | `GET /api/v1/models` dengan token | 200, hanya untuk admin internal |

- [ ] Body `POST /api/v1/recommendations` memakai `UserRequestSchema` yang sudah ada tanpa menambah field wajib baru.
- [ ] Jangan mengirim `user_id` ke Orchestrator. Bila main backend butuh riwayat pengguna, simpan pemetaan `user_id -> request_id` di database main backend sendiri.
- [ ] Respons `RecommendationResponseSchema` diteruskan atau dipetakan di main backend tanpa mengubah `request_id`, urutan rekomendasi, ranking score, atau status domain.
- [ ] Untuk respons 500, main backend mengembalikan pesan umum dan tidak meneruskan detail exception internal.
- [ ] Bila memakai polling, gunakan `request_id` dari body respons POST, bukan ID buatan frontend.

### 6.3 Uji integrasi

- [ ] Uji dari lingkungan staging main backend dengan token dan URL Space nyata.
- [ ] Kirim satu request rekomendasi valid dari main backend dan terima 200.
- [ ] Simpan `request_id` di database main backend, lalu panggil GET lewat backend dan cocokkan hasilnya.
- [ ] Uji payload tidak valid -> backend meneruskan atau memetakan 422 dengan pesan yang aman.
- [ ] Uji token salah -> 401 dan alarm konfigurasi, bukan kebocoran detail.
- [ ] Uji timeout jaringan atau Space tidur -> main backend mengembalikan 504/502 yang jelas dan tidak crash.
- [ ] Uji bahwa frontend tidak pernah menerima `ORCHESTRATOR_SERVICE_TOKEN` atau `MONGODB_URI`.
- [ ] Uji CORS: browser hanya memanggil domain main backend. Orchestrator tidak perlu CORS publik untuk pemanggilan server-to-server.

Kriteria lulus: main backend berhasil meminta rekomendasi vendor melalui Space, GET roundtrip cocok, error tertangani, dan token tidak pernah terekspos ke frontend.

## Tahap 7 - Operasional, Monitoring, dan Rollback

- [ ] Pasang monitoring eksternal untuk `GET /health` dari server monitoring atau uptime checker.
- [ ] Pasang pengecekan berkala terproteksi untuk `/api/v1/health` dan `/api/v1/models`.
- [ ] Pantau ukuran database, jumlah koneksi, dan pertumbuhan `recommendation_logs` di Atlas. Batas Free/M0 mencakup 0.5 GB data dan indeks, termasuk `recommendation_logs`.
- [ ] Sepakati kebijakan retensi log sebelum trafik ramai. Jangan memasang TTL diam-diam karena dapat mengubah hasil GET untuk ID lama.
- [ ] Catat prosedur rotasi `ORCHESTRATOR_SERVICE_TOKEN`: buat token baru, simpan di HF Secrets, update secret main backend, restart terkendali, verifikasi, lalu nonaktifkan token lama.
- [ ] Catat prosedur rotasi kredensial Atlas: buat user/password baru scoped database Space, update `MONGODB_URI` di HF Secrets, restart, verifikasi, lalu nonaktifkan kredensial lama.
- [ ] Siapkan rollback: bila Space gagal, blok trafik di main backend atau arahkan kembali ke versi stabil; jangan memakai database produksi sebagai target rollback.
- [ ] Simpan bukti acceptance test live tanpa token atau URI asli.

## Definition of Done

- [ ] Repo Tahap 2 sudah di-commit dan di-push ke Space.
- [ ] Space Gradio SDK running di port 7860 dengan database Atlas Space terpisah dan ter-seed.
- [ ] Seluruh Secrets/Variables Space terisi dan `EXPOSE_API_DOCS=false`, `ENABLE_LEGACY_ROUTES=false`.
- [ ] `/health` publik minimal, seluruh `/api/v1/*` terproteksi Bearer token, docs dan legacy 404.
- [ ] Satu POST rekomendasi live berhasil dan tersimpan tepat satu siklus di `recommendation_logs` database Space.
- [ ] Database produksi tidak berubah oleh uji Space.
- [ ] Main backend staging berhasil memanggil endpoint kanonik dengan token dan menangani semua status error utama.
- [ ] Tidak ada token, URI, atau exception internal di repo, log publik, halaman status, atau respons ke pengguna.
