# 00 — Architecture & System Boundaries

## 1. Tujuan Sistem

Membangun *decision-support system* untuk rekomendasi vendor pengadaan barang berbasis **FastAPI + LangGraph + LangChain + OpenRouter (OpenAI-compatible LLM & Embedding) + MongoDB Atlas Vector Search + Python ML (`.joblib`)**.

Sistem ini **bukan sistem transaksi**: sistem tidak melakukan pemesanan atau pembayaran otomatis, melainkan:
1. Mengambil kandidat vendor dari **MongoDB Atlas Vector Search** (`$vectorSearch` pada embedding vendor) dan filter jarak dari lokasi device pengguna.
2. Menjalankan fallback pencarian eksternal (Google Maps / Places) jika kandidat valid internal belum mencukupi, lalu menormalisasi hasilnya ke **13 kolom dataset standar**.
3. Menyaring kandidat menggunakan **Model 1 (Curation)**.
4. Mengurutkan vendor valid berdasarkan preferensi bobot pengguna menggunakan **Model 2 (Ranking CBF)** dan memilih **maksimal 3 vendor terbaik**.
5. Mengunci urutan rekomendasi (*ranking freeze*), lalu menjalankan **Staged Parallel Enrichment** (Business, Product, Shipping).
6. Menyusun penjelasan berbasis fakta tervalidasi menggunakan **LLM (OpenRouter)** dengan *structured output*.

---

## 2. Stack Teknologi yang Disepakati

| Komponen | Pilihan Teknologi | Catatan |
| :--- | :--- | :--- |
| LLM & Embedding | OpenRouter API (`langchain-openai`, OpenAI-compatible) | Default OpenRouter; mudah switch ke Hugging Face Inference / Groq / Gemini via `.env` |
| Workflow Orchestration | LangGraph | Mengelola state, percabangan, loop fallback, dan staged enrichment |
| LLM & Tool Integration | LangChain | Structured output & interface tools terbatas |
| Backend API | FastAPI (Python 3.11+) | Dideploy pada Hugging Face Spaces (port `7860`) |
| Database & Vector | MongoDB Atlas (`AsyncMongoClient` + `$vectorSearch`) | Driver async; menyimpan 13 kolom dataset + GeoJSON `2dsphere` + `embedding` vector |
| Model ML | `scikit-learn` / `joblib` | Model 1 (`firaza_vendor_classifier.joblib`) & Model 2 (`vendor_cbf_artifact.joblib`) |
| Web Search (Free) | DuckDuckGo Search (`ddgs`) | Gratis, tanpa API key, dilengkapi rate-limit & timeout |
| Web Fetch & Extract (Free) | `httpx` + `trafilatura` / `beautifulsoup4` | Ringan untuk HF Spaces, dilengkapi proteksi SSRF |
| Location & Geocoding (Free) | Device Geolocation (`lat`, `lon`) + Nominatim (OSM) | Koordinat langsung dari device user; reverse geocoding gratis untuk wilayah |
| Fallback Vendor Discovery | Google Maps / Places API | Hanya dipanggil saat kandidat valid internal kurang atau detail bisnis kurang |
| Shipment Rate | `ShippingProviderAdapter` (Python Service) | Deterministik; otomatis `skipped` jika provider belum dikonfigurasi atau input tidak lengkap |

---

## 3. Prinsip Pembagian Tanggung Jawab

Jangan menyerahkan seluruh keputusan ke LLM. Setiap layer memiliki batas tegas:

### 3.1 Python Deterministic Services
Mengendalikan seluruh logika bisnis, angka, dan validasi:
- Validasi payload input/output (Pydantic v2).
- Query MongoDB, perhitungan jarak geospasial, dan deduplikasi vendor.
- Inferensi Model 1 (`.joblib`) dan Model 2 (ranking scoring).
- Pembatasan Top-3 dan penguncian urutan (*ranking freeze*).
- Perhitungan berat total, nilai barang ($P_{\text{unit}} \times Q$), dan validasi syarat shipment.
- Manajemen kuota, cache, idempotency, dan penyimpanan hasil ke MongoDB.

### 3.2 LangGraph Workflow Orchestration
Mengendalikan alur eksekusi dan state:
- Transisi antar-node dan *conditional edges*.
- Loop fallback ke Google Places jika kandidat valid pasca-kurasi kurang dari target.
- Eksekusi paralel yang terkontrol pada tahap enrichment.
- Penanganan kegagalan parsial (*graceful degradation*) tanpa menjatuhkan seluruh request.

### 3.3 LLM / LangChain (`OpenRouter` / OpenAI-compatible)
Mengolah informasi tidak terstruktur saja:
- Ekstraksi spesifikasi, harga, satuan, dan kecocokan produk dari konten halaman web vendor.
- Ekstraksi informasi bisnis tambahan jika sumber tidak terstruktur.
- Menyusun ringkasan dan perbandingan rekomendasi akhir berdasarkan JSON tervalidasi.

**Larangan Keras untuk LLM:**
- Tidak menentukan apakah vendor `VALID` atau `INVALID`.
- Tidak menghitung atau mengubah `rank` maupun `ranking_score`.
- Tidak menambahkan vendor di luar daftar `selected_vendors`.
- Tidak mengarang harga, stok, berat, ongkos kirim, atau legalitas usaha.

---

## 4. Non-Negotiable Invariants & Security Guardrails

1. **Ranking Invariance:** Urutan `(vendor_id, rank, ranking_score)` sebelum dan sesudah enrichment **harus identik**. Wajib diverifikasi lewat fungsi assertion sebelum membangun response akhir.
2. **No Fabricated Numbers:** Jika harga, berat, stok, atau tarif shipment tidak ditemukan, field bernilai `null` dengan status eksplisit (`not_found`, `skipped`, `unavailable`).
3. **Prompt Injection Isolation:** Teks yang diambil dari website eksternal adalah *untrusted input*. Selalu bungkus konten HTML/teks website dalam tag pembatas (mis. `<untrusted_vendor_page>...</untrusted_vendor_page>`) dan instruksikan LLM mengabaikan perintah apa pun di dalam konten tersebut.
4. **SSRF Protection pada `website_tool`:** Sebelum melakukan `httpx.get(url)`:
   - Hanya izinkan skema `http` dan `https`.
   - Resolve DNS dan blokir IP loopback (`127.0.0.0/8`, `::1`), private network (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), link-local (`169.254.0.0/16`), dan metadata endpoints.
   - Batasi jumlah redirect (max 3) dan ukuran body respons (mis. max 2 MB).
5. **Ephemeral Container Awareness (HF Spaces):** Jangan simpan state bisnis, log, atau cache permanen di filesystem container; simpan di MongoDB.

---

## 5. Struktur Target Repository

```text
procurement-recommender/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── recommendation.py
│   │   ├── shipping.py
│   │   ├── vendor.py
│   │   └── health.py
│   ├── schemas/
│   │   ├── request.py
│   │   ├── vendor.py
│   │   ├── product.py
│   │   ├── enrichment.py
│   │   ├── shipping.py
│   │   └── response.py
│   ├── graph/
│   │   ├── state.py
│   │   ├── builder.py
│   │   ├── edges.py
│   │   └── nodes/
│   │       ├── validation.py
│   │       ├── retrieval.py
│   │       ├── discovery.py
│   │       ├── curation.py
│   │       ├── ranking.py
│   │       ├── enrichment.py
│   │       ├── synthesis.py
│   │       └── response.py
│   ├── agents/
│   │   ├── product_extractor.py
│   │   └── synthesis_agent.py
│   ├── tools/
│   │   ├── places_tool.py
│   │   ├── website_tool.py
│   │   ├── product_tool.py
│   │   ├── district_tool.py
│   │   └── shipping_adapter.py
│   ├── services/
│   │   ├── retrieval_service.py
│   │   ├── curation_service.py
│   │   ├── ranking_service.py
│   │   ├── enrichment_service.py
│   │   ├── shipping_service.py
│   │   ├── quota_service.py
│   │   └── response_service.py
│   ├── models/
│   │   └── model_loader.py
│   ├── database/
│   │   ├── mongodb.py
│   │   └── repositories/
│   │       ├── vendor_repository.py
│   │       ├── product_repository.py
│   │       ├── curation_repository.py
│   │       ├── enrichment_repository.py
│   │       ├── shipping_repository.py
│   │       └── log_repository.py
│   └── utils/
│       ├── distance.py
│       ├── normalization.py
│       ├── security.py
│       ├── concurrency.py
│       ├── logging.py
│       └── provenance.py
├── models/                               # Artefak ML (.joblib) di root project
│   ├── curation/
│   │   └── firaza_vendor_classifier.joblib
│   └── ranking-cbf/
│       └── vendor_cbf_artifact.joblib
├── docs/
├── tests/
├── app.py                                # entrypoint Gradio SDK + FastAPI (HF Space)
├── requirements.txt                      # dependensi runtime/Space
├── requirements-dev.txt                  # dependensi test lokal
├── .env.example
└── README.md
```

> **Catatan:** Jangan membuat file kosong sekaligus. Bangun modul secara bertahap sesuai urutan fase pada [05-api-testing-and-deployment.md](./05-api-testing-and-deployment.md).
