# **Implementation Blueprint — Agentic AI Procurement Recommender**

Kita gunakan enam keputusan yang sudah kamu tetapkan sebagai dasar desain. Blueprint ini akan menjadi acuan implementasi backend, integrasi model, database, dan workflow LangChain.

Ada satu keputusan arsitektur yang saya rekomendasikan sejak awal: **gunakan LangGraph untuk mengatur workflow, LangChain untuk integrasi LLM dan tools, serta Python service biasa untuk proses deterministik.**

Alasannya, sistem ini bukan sekadar chatbot yang menerima pertanyaan lalu memanggil tools. Sistem memiliki tahapan yang saling bergantung, state yang harus dipertahankan, batas pemanggilan API, percabangan ketika data tidak tersedia, dan aturan bahwa ranking tidak boleh berubah setelah enrichment.

## **1. Konteks dan tujuan sistem**

### **1.1 Tujuan**

Membangun sistem rekomendasi vendor pengadaan barang yang membantu pengguna:

1. Menemukan vendor berdasarkan kategori produk dan lokasi.
2. Menyaring vendor yang relevan menggunakan Model 1.
3. Mengurutkan vendor berdasarkan preferensi pengguna menggunakan Model 2.
4. Memperkaya informasi bisnis dan produk dari sumber eksternal.
5. Menghitung estimasi ongkos kirim jika data yang diperlukan tersedia.
6. Menghasilkan penjelasan rekomendasi berbasis data yang berhasil dikumpulkan.

Sistem berfungsi sebagai *decision-support system*, bukan sistem transaksi. Sistem tidak melakukan pemesanan atau pembayaran otomatis.

### **1.2 Batasan dan keputusan arsitektur**

| Aspek                  | Keputusan                                                |
| ---------------------- | -------------------------------------------------------- |
| LLM utama              | Gemini API                                               |
| Backend                | FastAPI pada Hugging Face Spaces                         |
| Database               | MongoDB                                                  |
| Model kurasi           | Python ML model, `.joblib`                               |
| Model ranking          | Python ML model/scoring pipeline, `.joblib`              |
| Workflow orchestration | LangGraph                                                |
| LLM/tool integration   | LangChain                                                |
| Sumber vendor utama    | Database internal                                        |
| Fallback pencarian     | Google Maps/Places                                       |
| Shipment               | API eksternal melalui Python service                     |
| Rekomendasi            | Maksimal 3 vendor                                        |
| Enrichment             | Paralel dengan concurrency limit dan timeout             |
| Ranking                | Final sebelum enrichment; tidak boleh berubah setelahnya |

### **1.3 Prinsip pembagian tanggung jawab**

Kita harus menghindari kesalahan umum dalam sistem agentic AI: menyerahkan seluruh keputusan kepada LLM.

**Python / deterministic services**

Mengendalikan keputusan sistem

- Validasi input.
- Query dan filter database.
- Perhitungan jarak.
- Inferensi Model 1 dan Model 2.
- Pembatasan jumlah vendor.
- Perhitungan berat dan validasi shipment.
- Validasi serta penyimpanan hasil.

**LangGraph / workflow orchestration**

Mengendalikan alur proses

- Menentukan node yang dijalankan.
- Mengatur urutan dan percabangan.
- Menjalankan enrichment secara paralel.
- Menangani kondisi gagal atau data tidak tersedia.
- Mempertahankan state antarproses.

**Gemini / LLM**

Mengolah informasi tidak terstruktur

- Membantu pencarian informasi vendor.
- Mengekstrak informasi produk dari sumber.
- Menyusun informasi enrichment.
- Membuat penjelasan rekomendasi berdasarkan fakta yang tersedia.

Gemini tidak menentukan validitas akhir vendor, tidak menghitung skor ranking, tidak mengubah urutan rekomendasi, dan tidak mengarang informasi yang tidak ditemukan.

# **2. Arsitektur sistem secara keseluruhan**

[Exploring Midjourney AI for Generating Software Architecture Diagrams: A Journey of Discovery](https://images.openai.com/static-rsc-4/q6SlHbayEqjXa8_PXMuILpowM7W5Dyk2327HGMVXyjcj35UPB4k8TGd8elrULSGUW-dedfdDM-GUl0AOfXEJMylaNuEm22ASHgLGOOUkDY8lcoRo5VZaOPWZfwmLBFc3QtxBZDeCdjWLquIOT9OnTFjPlZcl3q8csbd7PBEDaPc?purpose=inline)

[linkedin.com](https://www.linkedin.com/pulse/exploring-midjourney-ai-generating-software-diagrams-journey-alam?utm_source=chatgpt.com)

Diagram konseptual alur yang akan kita implementasikan:

```
Frontend
   |
   v
FastAPI: POST /api/v1/recommend
   |
   v
Input Validation
   |
   v
LangGraph Workflow
   |
   +--> Retrieve Internal Vendors (MongoDB)
   |          |
   |          v
   |     Candidate Evaluation
   |          |
   |          +--> Insufficient candidates?
   |                    |
   |                    +--> Google Maps Fallback
   |                    |
   |                    v
   +--------> Normalize & Deduplicate
              |
              v
         Model 1: Curation
              |
              v
         Model 2: Ranking
              |
              v
         Select Top 3
              |
              v
       Freeze Recommendation Order
              |
              v
       Parallel Enrichment
          /      |       \
         v       v        v
      Business Product  Shipping
      Details  Details  Service
          \      |       /
           \     |      /
              v
        Validate Enrichment
              |
              v
        Gemini Synthesis
              |
              v
        Final API Response
```

Satu hal yang perlu ditegaskan: Google Maps fallback berada di tahap retrieval sebelum Model 1 dan Model 2. Sementara Google Places Details untuk melengkapi detail tiga vendor terpilih berada di tahap enrichment. Kedua pemanggilan ini memiliki tujuan berbeda.

# **3. Desain workflow LangGraph**

Kita definisikan workflow sebagai sekumpulan node. Setiap node memiliki tanggung jawab tunggal, membaca state, menjalankan proses, lalu menulis hasilnya kembali ke state.

## **3.1 Daftar node**

| No. | Node                          | Tanggung jawab                                    | Teknologi                |
| --- | ----------------------------- | ------------------------------------------------- | ------------------------ |
| 1   | `validate_request`            | Memvalidasi struktur dan nilai input              | Pydantic                 |
| 2   | `retrieve_internal_vendors`   | Mengambil vendor dari MongoDB                     | PyMongo                  |
| 3   | `check_candidate_sufficiency` | Memeriksa apakah kandidat internal mencukupi      | Python                   |
| 4   | `discover_external_vendors`   | Mencari kandidat tambahan                         | Google Places API        |
| 5   | `normalize_candidates`        | Menyamakan format dan menghapus duplikasi         | Python                   |
| 6   | `curate_vendors`              | Menjalankan Model 1                               | Joblib / scikit-learn    |
| 7   | `check_valid_vendors`         | Memeriksa hasil kurasi                            | Python                   |
| 8   | `rank_vendors`                | Menjalankan Model 2 dan preferensi pengguna       | Joblib / Python          |
| 9   | `freeze_recommendations`      | Menetapkan maksimal tiga vendor dan urutannya     | Python                   |
| 10  | `enrich_vendors`              | Memperkaya informasi ketiga vendor secara paralel | LangChain tools + Python |
| 11  | `validate_enrichment`         | Memeriksa hasil dan provenance                    | Pydantic / Python        |
| 12  | `synthesize_response`         | Membuat penjelasan akhir                          | Gemini                   |
| 13  | `build_response`              | Membentuk response JSON                           | Pydantic                 |

Node tambahan untuk menangani error dan logging dapat dibuat sebagai utility atau bagian dari node yang bersangkutan. Tidak semuanya harus menjadi node terpisah.

## **3.2 Conditional edges**

LangGraph mendukung percabangan berdasarkan kondisi hasil proses.

Kita memerlukan beberapa percabangan utama:

**A. Pemeriksaan kandidat internal**

```
Retrieve Internal Vendors
          |
          v
Check Candidate Sufficiency
          |
     +----+----+
     |         |
  Cukup     Kurang
     |         |
     |    Google Maps
     |      Fallback
     |         |
     +----+----+
          |
    Normalize Data
```

Definisi `cukup` sebaiknya berdasarkan jumlah kandidat valid yang dibutuhkan untuk mendapatkan maksimal tiga rekomendasi, dengan mempertimbangkan hasil Model 1. Karena itu, jangan hanya melihat jumlah dokumen hasil query mentah.

Untuk tahap awal, sistem dapat melakukan fallback ketika jumlah kandidat internal yang tersedia belum mencukupi target pencarian. Jika hasil kurasi akhirnya tetap kurang dari tiga, sistem mengembalikan jumlah yang benar-benar tersedia.

**B. Pemeriksaan hasil kurasi**

```
Model 1: Curation
        |
        v
Check Valid Vendors
        |
   +----+----+
   |         |
 Ada       Tidak ada
 VALID       VALID
   |         |
 Model 2   No Recommendation
```

Vendor `UNCERTAIN` tidak otomatis diperlakukan sebagai `VALID`. Status tersebut dapat disimpan untuk evaluasi atau pemeriksaan lebih lanjut.

**C. Pemeriksaan shipment**

Shipment berjalan sebagai bagian dari enrichment paralel, tetapi setiap vendor memiliki status shipment sendiri.

```
Selected Vendor
      |
      v
Check Shipping Inputs
      |
 +----+------+------+
 |           |      |
 Lengkap   Berat   Nilai barang
           tidak   tidak tersedia
           ada
 |           |      |
 Request    Skipped Skipped
 API
 |
 Normalize Result
```

Dengan demikian, kegagalan shipment satu vendor tidak menghentikan enrichment vendor lainnya.

## **3.3 Graph workflow yang disarankan**

\#chatgpt-mermaid-\_r_1rt\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_1rt\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_1rt\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_1rt\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_1rt\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_1rt\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_1rt\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_1rt\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_1rt\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_1rt\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1rt\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1rt\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_1rt\_ p{margin:0;}#chatgpt-mermaid-\_r_1rt\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_1rt\_ .label text,#chatgpt-mermaid-\_r_1rt\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ .node rect,#chatgpt-mermaid-\_r_1rt\_ .node circle,#chatgpt-mermaid-\_r_1rt\_ .node ellipse,#chatgpt-mermaid-\_r_1rt\_ .node polygon,#chatgpt-mermaid-\_r_1rt\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .rough-node .label text,#chatgpt-mermaid-\_r_1rt\_ .node .label text,#chatgpt-mermaid-\_r_1rt\_ .image-shape .label,#chatgpt-mermaid-\_r_1rt\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_1rt\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .rough-node .label,#chatgpt-mermaid-\_r_1rt\_ .node .label,#chatgpt-mermaid-\_r_1rt\_ .image-shape .label,#chatgpt-mermaid-\_r_1rt\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_1rt\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_1rt\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1rt\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1rt\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_1rt\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_1rt\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_1rt\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_1rt\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_1rt\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_1rt\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1rt\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_1rt\_ .icon-shape,#chatgpt-mermaid-\_r_1rt\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_1rt\_ .icon-shape p,#chatgpt-mermaid-\_r_1rt\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_1rt\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_1rt\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_1rt\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_1rt\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_1rt\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_1rt\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_1rt\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_1rt\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_1rt\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1rt\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_1rt\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1rt\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_1rt\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_1rt\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_1rt\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_1rt\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .node rect,#chatgpt-mermaid-\_r_1rt\_ .node circle,#chatgpt-mermaid-\_r_1rt\_ .node ellipse,#chatgpt-mermaid-\_r_1rt\_ .node polygon,#chatgpt-mermaid-\_r_1rt\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_1rt\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_1rt\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_1rt\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_1rt\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1rt\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Validate RequestRetrieve Internal VendorsCandidate Sufficiency?Google Maps FallbackNormalize CandidatesModel 1: CurationValid Vendors Available?Return No RecommendationModel 2: RankingFreeze Top 3Parallel EnrichmentValidate EnrichmentGemini SynthesisBuild API ResponseInsufficientSufficientNoYes

Untuk enrichment paralel, node `Parallel Enrichment` akan menjalankan beberapa pekerjaan independen untuk masing-masing vendor. Secara internal, pekerjaan tersebut dapat dibagi lagi menjadi business, product, dan shipping enrichment.

# **4. Desain LangGraph State**

State adalah objek yang membawa informasi dari satu node ke node berikutnya. Ini bagian penting karena kita ingin workflow dapat dilacak, diuji, dan ditangani ketika salah satu proses gagal.

Saya menyarankan menggunakan `TypedDict` untuk state utama dan Pydantic untuk validasi payload.

## **4.1 ProcurementState**

```
from typing import TypedDict, Anyclass ProcurementState(TypedDict, total=False):    # Request    request_id: str    request: dict    # Retrieval    internal_candidates: list[dict]    external_candidates: list[dict]    candidates: list[dict]    retrieval_metadata: dict    # Curation    curated_vendors: list[dict]    curation_metadata: dict    # Ranking    ranked_vendors: list[dict]    selected_vendors: list[dict]    ranking_metadata: dict    # Enrichment    enrichment_results: dict    shipping_results: dict    enrichment_metadata: dict    # Response    response_text: str    final_response: dict    # Errors and trace    errors: list[dict]    execution_trace: list[dict]
```

`selected_vendors` merupakan hasil yang sudah dibekukan. Setelah node `freeze_recommendations`, node berikutnya hanya boleh memperbarui bagian enrichment dan metadata, bukan data ranking.

Secara implementasi, kita bisa membuat fungsi yang memvalidasi invariant tersebut sebelum membangun response akhir:

```
def validate_ranking_invariant(    selected_vendors: list[dict],    enriched_vendors: list[dict]):    expected = [        (v["vendor_id"], v["rank"])        for v in selected_vendors    ]    actual = [        (v["vendor_id"], v["rank"])        for v in enriched_vendors    ]    if expected != actual:        raise ValueError("Recommendation order was modified")
```

## **4.2 Mengapa state tidak menyimpan semua data mentah?**

State tidak harus menjadi tempat penyimpanan permanen seluruh dokumen vendor atau seluruh halaman website.

Gunakan state untuk membawa data yang dibutuhkan antar-node. Data besar seperti HTML halaman website, hasil crawling mentah, atau log request lebih baik disimpan di storage/database dan state hanya menyimpan referensi atau ringkasannya.

Ini akan membantu menjaga ukuran state, efisiensi token, dan kemudahan debugging.

# **5. Desain retrieval dan Model 1**

## **5.1 Retrieval dari MongoDB**

Query awal harus menggunakan filter terstruktur:

- Kategori produk.
- Keyword atau atribut produk.
- Jarak maksimal.
- Status data vendor.
- Ketersediaan informasi lokasi.

Untuk data geografis, MongoDB dapat menggunakan indeks `2dsphere` dan operasi geospatial. Vector Search dapat digunakan sebagai tambahan untuk pencarian semantik, bukan menggantikan filter kategori dan lokasi.

Dengan dataset awal 120 vendor, kita tidak perlu langsung membuat sistem vector retrieval yang kompleks. Implementasikan filter terstruktur terlebih dahulu, lalu ukur apakah pencarian semantik memang meningkatkan recall kandidat.

## **5.2 Google Maps fallback**

Jika kandidat internal tidak cukup, pencarian eksternal dijalankan.

Hasil dari Google Maps perlu dinormalisasi menjadi VendorSchema yang sama dengan data internal. Identitas vendor sebaiknya menggunakan `place_id` apabila tersedia.

Perlu ada proses deduplikasi untuk mencegah vendor yang sudah ada di MongoDB muncul kembali sebagai kandidat eksternal.

Simpan juga metadata:

- Sumber pencarian.
- Waktu pencarian.
- Query atau keyword.
- `place_id`.
- Status verifikasi.
- Status apakah vendor sudah pernah dievaluasi Model 1.

## **5.3 Model 1 — Curation**

Model 1 menggunakan `.joblib` dan bertugas mengklasifikasikan kandidat menjadi:

- `VALID`
- `INVALID`
- `UNCERTAIN`

Sebelum implementasi, kita perlu memastikan arti label `keakuratan` pada dataset yang sudah tersedia. Jangan langsung menganggap nilai 1, 0.5, dan 0 sebagai label klasifikasi final sebelum definisinya dikonfirmasi.

Hasil inferensi sebaiknya disimpan bersama:

```
{
  "vendor_id": "vendor_001",
  "category": "sarung",
  "status": "VALID",
  "confidence": 0.95,
  "model_version": "1.0.0",
  "evaluated_at": "2026-12-16T10:00:00Z"
}
```

Status kurasi perlu memiliki konteks kategori. Sebuah toko dapat relevan untuk sarung tetapi belum tentu relevan untuk kardus.

# **6. Desain Model 2 — Ranking**

Model 2 menerima vendor yang sudah lolos kurasi dan mengurutkannya berdasarkan preferensi pengguna.

## **6.1 Default ranking weights**

Kita dapat menggunakan default awal berikut:

| Fitur         | Bobot awal |
| ------------- | ---------- |
| Jarak         | 0,40       |
| Rating        | 0,30       |
| Jumlah ulasan | 0,30       |
| **Total**     | **1,00**   |

Ini adalah bobot awal untuk diuji, bukan bobot yang sudah terbukti optimal.

Jika pengguna mengubah bobot, backend harus memvalidasi nilai dan memastikan jumlah bobotnya sama dengan 1. Alternatifnya, backend dapat melakukan normalisasi jika produk memang ingin menerima bobot bebas, tetapi sebaiknya perilaku tersebut ditentukan secara eksplisit.

## **6.2 Fitur ranking**

| Fitur        | Pengolahan                                                             |
| ------------ | ---------------------------------------------------------------------- |
| Jarak        | Semakin dekat semakin tinggi skor                                      |
| Rating       | Normalisasi rating                                                     |
| Review count | Transformasi log atau metode lain agar angka ekstrem tidak mendominasi |

Untuk rating, gunakan Bayesian smoothing agar vendor dengan satu ulasan bintang lima tidak otomatis mengalahkan vendor dengan banyak ulasan dan rating yang konsisten.

Contoh:

\\[ R\_{\text{Bayes}} = \frac{v}{v+m}R+\frac{m}{v+m}C \\]

Keterangan:

- \\(R\\): rating vendor.
- \\(v\\): jumlah ulasan vendor.
- \\(C\\): rata-rata rating keseluruhan.
- \\(m\\): minimum ulasan yang ditentukan sebagai parameter smoothing.

Jarak juga perlu dikonversi menjadi skor yang konsisten dengan arah preferensi: semakin dekat, semakin tinggi.

## **6.3 Catatan penting mengenai&#x20;**`.joblib`

Ada dua kemungkinan implementasi:

1. Model ranking menghasilkan skor dasar dari fitur vendor, lalu Python menerapkan preferensi pengguna melalui weighted scoring.
2. Model ranking dibangun sebagai scoring pipeline yang menerima fitur dan bobot sebagai input.

Karena dataset sekarang belum memiliki label interaksi pengguna atau preferensi pembelian, saya menyarankan baseline weighted scoring yang dapat dievaluasi terlebih dahulu. Jangan mengklaim model sudah belajar preferensi pengguna jika data latihnya belum mendukung klaim tersebut.

Artefak `.joblib` dapat menyimpan preprocessing atau komponen scoring yang diperlukan, sementara bobot dinamis tetap diterapkan oleh ranking service.

**Hasil akhirnya:** tiga vendor dipilih dan diberi `rank` sebelum enrichment dimulai.

# **7. Desain parallel enrichment**

Ini bagian utama penggunaan LangChain dan Gemini dalam sistem kita.

Setelah `freeze_recommendations`, sistem memiliki maksimal tiga vendor. Setiap vendor akan menjalani tiga proses enrichment:

1. Business enrichment.
2. Product enrichment.
3. Shipping enrichment.

Ketiganya dapat berjalan secara paralel, selama masing-masing memiliki input yang cukup.

## **7.1 Struktur proses enrichment**

**Selected vendors — ranking sudah dikunci**

**Vendor 1**

Rank 1

**Vendor 2**

Rank 2

**Vendor 3**

Rank 3

**Setiap vendor menjalankan enrichment**

**Business**

Google Places

**Product**

Website / katalog

**Shipping**

Shipment API

**Merge enrichment results**

Gabungkan hasil tanpa mengubah urutan ranking.

Ada sembilan kemungkinan pekerjaan untuk tiga vendor, tetapi tidak semua harus dijalankan. Contohnya, shipping akan dilewati jika berat atau nilai barang tidak tersedia.

## **7.2 Strategi concurrency**

Jangan membuat setiap tool berjalan tanpa batas. Kita perlu mengatur concurrency pada dua level:

- Jumlah vendor yang diproses bersamaan.
- Jumlah request eksternal yang aktif.

Untuk implementasi awal, konfigurasi yang masuk akal:

| Parameter                      | Nilai awal                            |
| ------------------------------ | ------------------------------------- |
| Maksimal vendor                | 3                                     |
| Maksimal enrichment task aktif | 3–5                                   |
| Timeout Google Places          | 10 detik                              |
| Timeout website retrieval      | 20 detik                              |
| Timeout shipment API           | 10 detik                              |
| Retry                          | Maksimal 1 kali untuk error sementara |
| Total workflow timeout         | 60–90 detik                           |

Angka ini adalah konfigurasi awal yang perlu diuji terhadap provider dan batas waktu Hugging Face Spaces, bukan jaminan SLA.

Gunakan `asyncio` dan semaphore untuk mengendalikan pekerjaan I/O-bound. Untuk pekerjaan blocking, gunakan async HTTP client atau jalankan pada thread pool sesuai library yang digunakan.

Contoh pola sederhana:

```
import asyncioENRICHMENT_LIMIT = 5async def run_enrichment_tasks(tasks):    semaphore = asyncio.Semaphore(ENRICHMENT_LIMIT)    async def limited_task(task):        async with semaphore:            try:                return await asyncio.wait_for(                    task,                    timeout=20                )            except asyncio.TimeoutError:                return {                    "status": "unavailable",                    "reason": "timeout"                }    return await asyncio.gather(        *[limited_task(task) for task in tasks],        return_exceptions=True    )
```

Dalam implementasi sebenarnya, timeout dapat berbeda untuk setiap jenis task. Jangan menggunakan satu timeout 20 detik untuk semua provider tanpa mempertimbangkan karakteristiknya.

## **7.3 Struktur tools LangChain**

Saya menyarankan tools dipisahkan berdasarkan tanggung jawab.

| Tool                          | Input utama                      | Output                    |
| ----------------------------- | -------------------------------- | ------------------------- |
| `get_place_details`           | `place_id` atau identitas vendor | Detail bisnis             |
| `search_vendor_website`       | Nama vendor dan lokasi           | URL sumber                |
| `extract_product_information` | URL dan spesifikasi yang dicari  | Data produk               |
| `resolve_district_code`       | Koordinat vendor                 | Kode kecamatan dan sumber |
| `calculate_shipping_rates`    | Parameter shipment               | Tarif kurir               |
| `validate_enrichment_data`    | Data enrichment                  | Hasil validasi            |

Tidak semua fungsi harus menjadi tool yang dapat dipilih bebas oleh Gemini. Contohnya:

- `calculate_shipping_rates` sebaiknya dipanggil oleh Python orchestration setelah validasi input.
- `validate_enrichment_data` sebaiknya deterministik.
- Gemini dapat menggunakan tools pencarian dan ekstraksi informasi yang sesuai, tetapi tidak perlu diberi akses untuk memanggil semua endpoint internal tanpa pembatasan.

Dengan demikian, LangGraph tetap mengontrol proses penting.

## **7.4 Alur business enrichment**

```
Selected Vendor
      |
      v
Check Existing Data
      |
      v
Has Google Place ID?
      |
   +--+--+
   |     |
  Yes    No
   |     |
   |  Search / Resolve
   |     |
   +--+--+
      |
      v
Google Places Details
      |
      v
Normalize Business Data
      |
      v
Persist Enrichment
```

Gunakan data internal yang sudah tersedia terlebih dahulu. Google Places dipanggil untuk melengkapi data yang kosong atau memverifikasi informasi yang memang perlu diperbarui.

## **7.5 Alur product enrichment**

```
Selected Vendor + User Product
          |
          v
Find Vendor Website
          |
          v
Search Product Catalog
          |
          v
Extract Product Information
          |
          v
Validate Specifications
          |
          v
Validate Price and Unit
          |
          v
Persist Product Enrichment
```

Kita perlu memastikan hasil ekstraksi sesuai dengan kebutuhan pengguna. Contohnya, jika pengguna meminta sarung katun dewasa, hasil ekstraksi sarung polyester tidak boleh dianggap sebagai produk yang sesuai hanya karena keyword-nya sama.

Gunakan status kecocokan produk, misalnya:

- `matched`
- `partially_matched`
- `not_matched`
- `not_found`

Status ini menjelaskan kesesuaian produk, bukan validitas bisnis vendor.

## **7.6 Alur district-code resolution**

Kode kecamatan asal vendor diperlukan oleh shipment API. Prosesnya:

```
Vendor Coordinates
       |
       v
Check Stored District Code
       |
       v
Is Mapping Valid?
       |
   +---+---+
   |       |
  Yes      No
   |       |
   |   Geocoding / Mapping
   |       |
   +---+---+
       |
       v
Validate Administrative Area
       |
       v
Persist Mapping + Provenance
```

Sebaiknya hasil pemetaan menyimpan:

```
{
  "latitude": -7.25,
  "longitude": 112.75,
  "district_code": "357801",
  "district_name": "Contoh Kecamatan",
  "mapping_source": "verified_mapping_provider",
  "resolved_at": "2026-12-16T10:00:00Z",
  "status": "verified"
}
```

Jangan mengasumsikan kode kecamatan dapat diperoleh dengan mengambil kode tertentu dari koordinat atau alamat secara manual. Gunakan provider pemetaan atau referensi administratif yang dapat diverifikasi. Simpan sumber dan tanggal pemetaan agar data bisa diperiksa kembali.

# **8. Desain shipment service**

Shipment bukan LLM tool yang menghitung sendiri ongkos kirim. Kita jadikan Python service deterministik.

## **8.1 Urutan validasi**

Sebelum request dikirim:

1. Pastikan `shipping.enabled == true`.
2. Pastikan kode kecamatan asal vendor tersedia dan valid.
3. Pastikan kode kecamatan tujuan tersedia.
4. Pastikan berat produk tersedia.
5. Hitung berat total berdasarkan kuantitas.
6. Pastikan nilai barang tersedia jika diwajibkan provider.
7. Kirim maksimal satu request untuk satu vendor.
8. Normalisasi tarif dan simpan hasilnya.

Contoh:

```
def build_shipping_request(    vendor,    request):    if not request["shipping"]["enabled"]:        return {            "status": "not_requested"        }    product = request["product"]    shipping = request["shipping"]    weight = shipping.get("weight_per_unit")    if weight is None:        return {            "status": "skipped",            "reason": "WEIGHT_NOT_AVAILABLE"        }    item_value = shipping.get("item_value")    if item_value is None:        return {            "status": "skipped",            "reason": "ITEM_VALUE_NOT_AVAILABLE"        }    origin = vendor.get("location", {}).get(        "district_code"    )    destination = request["destination"].get(        "district_code"    )
```

Perhatikan bahwa contoh ini menganggap `weight_per_unit` sudah menggunakan satuan yang diterima provider setelah konversi. Konversi dan validasi satuan harus dibuat eksplisit di implementasi.

## **8.2 Batas kuota**

Buat `quota_manager` yang mencatat jumlah request shipment, minimal:

- Request berhasil.
- Request gagal.
- Request timeout.
- Request retry.
- Vendor yang menggunakan request.
- Waktu request.

Jangan melakukan pemanggilan ulang hanya karena proses enrichment dijalankan kembali. Gunakan idempotency key internal atau cache berdasarkan kombinasi parameter shipment dan waktu quote, sesuai aturan provider.

# **9. Database design MongoDB**

Kita perlu membedakan data identitas vendor, produk, evaluasi model, dan hasil enrichment. Jangan menyimpan seluruh data dalam satu dokumen besar karena kebutuhan pembaruan dan masa berlaku informasinya berbeda.

## **9.1 Collections**

| Collection            | Isi                                      |
| --------------------- | ---------------------------------------- |
| `vendors`             | Identitas dan lokasi vendor              |
| `vendor_products`     | Produk, kategori, spesifikasi, dan harga |
| `vendor_curation`     | Hasil Model 1 per vendor dan kategori    |
| `vendor_enrichment`   | Informasi bisnis dan hasil enrichment    |
| `shipping_quotes`     | Tarif shipment dan parameter quote       |
| `recommendation_logs` | Riwayat request, ranking, dan response   |
| `model_registry`      | Versi model dan metadata deployment      |

Jika menggunakan MongoDB Atlas Vector Search, embedding dapat disimpan pada collection terpisah atau bagian khusus dari dokumen yang sesuai. Tetapi jangan menganggap vector search wajib untuk versi pertama.

## **9.2 Hubungan data**

\#chatgpt-mermaid-\_r_1u2\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_1u2\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_1u2\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_1u2\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_1u2\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1u2\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_1u2\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_1u2\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_1u2\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_1u2\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_1u2\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_1u2\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1u2\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_1u2\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_1u2\_ p{margin:0;}#chatgpt-mermaid-\_r_1u2\_ .entityBox{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_1u2\_ .relationshipLabelBox{fill:rgb(48, 48, 48);opacity:0.7;background-color:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_1u2\_ .relationshipLabelBox rect{opacity:0.5;}#chatgpt-mermaid-\_r_1u2\_ .labelBkg{background-color:rgba(48, 48, 48, 0.5);}#chatgpt-mermaid-\_r_1u2\_ .edgeLabel{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_1u2\_ .edgeLabel .label rect{fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_1u2\_ .edgeLabel .label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1u2\_ .edgeLabel .label{fill:rgb(31, 78, 148);font-size:14px;}#chatgpt-mermaid-\_r_1u2\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_1u2\_ .edge-pattern-dashed{stroke-dasharray:8,8;}#chatgpt-mermaid-\_r_1u2\_ .node rect,#chatgpt-mermaid-\_r_1u2\_ .node circle,#chatgpt-mermaid-\_r_1u2\_ .node ellipse,#chatgpt-mermaid-\_r_1u2\_ .node polygon{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_1u2\_ .relationshipLine{stroke:rgb(175, 175, 175);stroke-width:1px;fill:none;}#chatgpt-mermaid-\_r_1u2\_ .marker{fill:none!important;stroke:rgb(175, 175, 175)!important;stroke-width:1;}#chatgpt-mermaid-\_r_1u2\_ [data-look=neo].labelBkg{background-color:rgba(48, 48, 48, 0.5);}#chatgpt-mermaid-\_r_1u2\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_1u2\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_1u2\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_1u2\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_1u2\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1u2\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_1u2\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_1u2\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}VENDORSVENDOR_PRODUCTSVENDOR_CURATIONVENDOR_ENRICHMENTSHIPPING_QUOTESRECOMMENDATION_LOGSoffersevaluatedenrichedquotedrecommended

## **9.3 Masa berlaku data**

Tidak semua data memiliki umur yang sama:

| Data                | Perlakuan                                                      |
| ------------------- | -------------------------------------------------------------- |
| Identitas vendor    | Simpan dan perbarui jika berubah                               |
| Koordinat           | Simpan sumber dan waktu verifikasi                             |
| Kode kecamatan      | Simpan sumber dan hasil pemetaan                               |
| Rating/review count | Perbarui sesuai kebutuhan                                      |
| Harga produk        | Beri waktu pengambilan dan freshness                           |
| Stok                | Informasi yang cepat berubah                                   |
| Tarif shipment      | Simpan sebagai quote bertanggal, bukan atribut permanen vendor |

Khusus harga dan stok, jangan menyajikan informasi lama seolah-olah merupakan harga dan stok saat ini.

# **10. Desain API backend**

Backend FastAPI akan menjadi pintu masuk sistem. Frontend tidak perlu berinteraksi langsung dengan Gemini, MongoDB, Google Maps, atau shipment provider.

## **10.1 Endpoint utama**

| Method | Endpoint                         | Fungsi                                |
| ------ | -------------------------------- | ------------------------------------- |
| `POST` | `/api/v1/recommend`              | Menjalankan pipeline rekomendasi      |
| `GET`  | `/api/v1/recommend/{request_id}` | Mengambil hasil rekomendasi tersimpan |
| `GET`  | `/api/v1/vendors/{vendor_id}`    | Mengambil detail vendor               |
| `GET`  | `/api/v1/health`                 | Health check                          |
| `GET`  | `/api/v1/models`                 | Informasi versi model aktif           |

Endpoint shipment internal dapat disediakan untuk testing dan kebutuhan backend:

| Method | Endpoint                 | Fungsi                       |
| ------ | ------------------------ | ---------------------------- |
| `POST` | `/api/v1/shipping/quote` | Menghitung quote satu vendor |

Namun, endpoint tersebut tidak harus dibuka ke frontend. Dalam alur rekomendasi normal, shipment dipanggil oleh workflow internal.

## **10.2 Request&#x20;**`/recommend`

Request menggunakan kontrak `UserRequestSchema` yang sudah ditetapkan.

Validasi Pydantic harus memeriksa:

- Kategori dan keyword tidak kosong.
- Kuantitas lebih besar dari nol.
- Koordinat berada pada rentang yang valid.
- Jarak maksimal positif.
- Jumlah vendor yang diminta tidak lebih dari tiga.
- Bobot ranking tidak negatif dan totalnya sesuai aturan.
- Satuan berat didukung.
- Nilai barang tidak negatif.
- Field opsional boleh `null`, tetapi tidak boleh diam-diam diberi nilai buatan.

## **10.3 Response status**

Gunakan status yang membedakan kegagalan keseluruhan dan keberhasilan sebagian.

| Status              | Makna                                                                |
| ------------------- | -------------------------------------------------------------------- |
| `success`           | Pipeline selesai dan hasil tersedia                                  |
| `partial_success`   | Rekomendasi tersedia, tetapi sebagian enrichment gagal atau dilewati |
| `no_recommendation` | Tidak ada vendor valid yang dapat direkomendasikan                   |
| `validation_error`  | Input tidak valid                                                    |
| `processing_error`  | Pipeline gagal pada tahap kritis                                     |

Contohnya, jika tiga vendor berhasil di-ranking, tetapi satu website tidak dapat diakses dan dua shipment dilewati, sistem tetap dapat mengembalikan `partial_success`.

## **10.4 Sinkron atau asynchronous API?**

Untuk versi awal, `POST /recommend` dapat menggunakan request-response langsung jika pengujian menunjukkan total waktu pemrosesan masih berada dalam batas yang aman.

Namun, karena pipeline melibatkan pencarian eksternal dan beberapa enrichment, kita sebaiknya menyiapkan kemungkinan pola asynchronous:

```
POST /recommend
       |
       v
202 Accepted
       |
       v
request_id
       |
       v
GET /recommend/{request_id}
       |
       v
processing / completed / failed
```

Jangan langsung membangun message broker atau sistem queue yang kompleks sebelum kebutuhan latensi dan concurrency terbukti. Tetapi desain `request_id` dan status proses sebaiknya sudah ada sejak awal agar migrasi lebih mudah.

# **11. Desain prompt Gemini**

Prompt perlu dibagi berdasarkan tugas, jangan menggunakan satu prompt besar untuk semua proses.

## **11.1 Prompt Product Enrichment**

Tugas:

- Memahami informasi produk yang diminta pengguna.
- Mencari informasi produk dari sumber vendor.
- Mengekstrak harga, spesifikasi, satuan, minimum pembelian, dan berat.
- Mengembalikan data terstruktur.
- Menyertakan sumber untuk setiap informasi.

Aturan inti:

```
You are a product information extraction assistant.

Your task is to collect and extract product information
from the provided vendor sources.

Rules:
1. Use only information supported by the provided sources.
2. Never invent product prices, stock, weight, or specifications.
3. Preserve the original unit and currency.
4. Distinguish missing information from unavailable sources.
5. Check whether the product matches the requested specifications.
6. Attach source references to extracted facts.
7. Return structured JSON following the provided schema.
8. Do not rank or recommend vendors.
```

Gemini dapat mengembalikan informasi terstruktur, tetapi hasilnya tetap harus divalidasi Python sebelum disimpan.

## **11.2 Prompt Business Enrichment**

Tugas:

- Mengidentifikasi informasi bisnis yang relevan.
- Mengambil atau mengekstrak alamat, kontak, website, dan jam operasional.
- Membedakan data yang ditemukan dari data yang tidak ditemukan.
- Tidak menganggap bisnis valid secara hukum hanya karena memiliki profil Google Maps.

## **11.3 Prompt Final Synthesis**

Gemini menerima data yang sudah tervalidasi dari semua tahap.

Prompt inti:

```
You are a procurement recommendation explanation assistant.

Your task is to explain the recommendations using only
the provided structured data.

Strict rules:
1. Preserve the given vendor ranking and order.
2. Never change vendor ranks or ranking scores.
3. Never add vendors that are not in the selected list.
4. Never invent product prices, shipping prices, stock,
   specifications, or business information.
5. Distinguish verified, estimated, unavailable,
   and not-found information.
6. Explain relevant differences between the selected vendors.
7. Mention when product information or shipping information
   is incomplete.
8. Do not claim that a vendor is legally verified or
   guarantees product quality without evidence.
9. Return the final explanation in the requested language.
```

Untuk menjaga ranking, lebih aman mengirim daftar rekomendasi yang sudah berisi `rank` dan skor final sebagai data read-only. Setelah Gemini menghasilkan teks, backend tetap mempertahankan objek rekomendasi dari Python. Gemini hanya mengisi `response_text`, bukan membangun ulang daftar vendor.

## **11.4 Output terstruktur dari Gemini**

Jangan biarkan Gemini mengembalikan JSON bebas yang langsung menjadi response API.

Gunakan structured output/Pydantic schema untuk hasil synthesis, misalnya:

```
from pydantic import BaseModelfrom typing import Listclass RecommendationExplanation(BaseModel):    summary: str    vendor_explanations: List[str]    limitations: List[str]
```

Kemudian backend memasukkan hasil tersebut ke `RecommendationResponseSchema`.

# **12. Struktur project Python**

Dengan arsitektur tersebut, saya menyarankan struktur repository berikut.

```
procurement-recommender/
│
├── app/
│   ├── main.py
│   ├── config.py
│   │
│   ├── api/
│   │   ├── recommendation.py
│   │   ├── shipping.py
│   │   ├── vendor.py
│   │   └── health.py
│   │
│   ├── schemas/
│   │   ├── request.py
│   │   ├── vendor.py
│   │   ├── product.py
│   │   ├── enrichment.py
│   │   ├── shipping.py
│   │   └── response.py
│   │
│   ├── graph/
│   │   ├── state.py
│   │   ├── builder.py
│   │   ├── nodes/
│   │   │   ├── validation.py
│   │   │   ├── retrieval.py
│   │   │   ├── discovery.py
│   │   │   ├── curation.py
│   │   │   ├── ranking.py
│   │   │   ├── enrichment.py
│   │   │   ├── synthesis.py
│   │   │   └── response.py
│   │   └── edges.py
│   │
│   ├── agents/
│   │   ├── enrichment_agent.py
│   │   └── synthesis_agent.py
│   │
│   ├── tools/
│   │   ├── places_tool.py
│   │   ├── website_tool.py
│   │   ├── product_tool.py
│   │   ├── district_tool.py
│   │   └── shipping_tool.py
│   │
│   ├── services/
│   │   ├── retrieval_service.py
│   │   ├── curation_service.py
│   │   ├── ranking_service.py
│   │   ├── enrichment_service.py
│   │   ├── shipping_service.py
│   │   ├── quota_service.py
│   │   └── response_service.py
│   │
│   ├── models/
│   │   ├── curation_model.joblib
│   │   ├── ranking_model.joblib
│   │   └── model_loader.py
│   │
│   ├── database/
│   │   ├── mongodb.py
│   │   └── repositories/
│   │       ├── vendor_repository.py
│   │       ├── product_repository.py
│   │       ├── curation_repository.py
│   │       ├── enrichment_repository.py
│   │       └── shipping_repository.py
│   │
│   └── utils/
│       ├── distance.py
│       ├── normalization.py
│       ├── concurrency.py
│       ├── logging.py
│       └── provenance.py
│
├── tests/
│   ├── test_schemas.py
│   ├── test_retrieval.py
│   ├── test_curation.py
│   ├── test_ranking.py
│   ├── test_enrichment.py
│   ├── test_shipping.py
│   └── test_graph.py
│
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

Pemisahan `graph`, `agents`, `tools`, dan `services` disengaja:

- `graph`: mengatur workflow.
- `agents`: konfigurasi dan perilaku LLM.
- `tools`: interface untuk kemampuan eksternal yang dapat dipanggil.
- `services`: logika bisnis deterministik.
- `models`: artefak ML dan loader.
- `repositories`: operasi database.

Tidak semua file perlu dibuat sekaligus. Struktur ini adalah target organisasi kode, bukan instruksi untuk membuat seluruh modul kosong sejak awal.

# **13. Tahapan implementation plan**

Saya menyarankan implementasi dibagi menjadi delapan fase. Jangan langsung mulai dari agent Gemini karena fondasi data dan model harus stabil terlebih dahulu.

1. **Fase 1 — Contract dan fondasi proyek**
   - Finalisasi Pydantic schemas.
   - Setup FastAPI.
   - Setup MongoDB.
   - Konfigurasi environment dan secret.
   - Buat health check.
   - Definisikan struktur logging dan request ID.

   *Output:* API dasar dan kontrak data yang dapat diuji.
2. **Fase 2 — Data preparation dan database**
   - Normalisasi dataset vendor yang ada.
   - Import data ke MongoDB.
   - Definisikan identitas unik vendor.
   - Buat indeks kategori dan geospasial.
   - Pisahkan data vendor dan produk.
   - Buat repository layer.

   *Output:* Database internal siap digunakan.
3. **Fase 3 — Model inference services**
   - Finalisasi target dan label Model 1.
   - Evaluasi curation model.
   - Evaluasi ranking baseline.
   - Simpan preprocessing dan model ke `.joblib`.
   - Buat loader model saat startup.
   - Buat service inferensi dan pengujian.

   *Output:* Model 1 dan Model 2 dapat digunakan melalui Python service.
4. **Fase 4 — Retrieval dan curation workflow**
   - Implementasi internal retrieval.
   - Implementasi Google Maps fallback.
   - Normalisasi dan deduplikasi.
   - Implementasi Model 1.
   - Implementasi conditional edges.
   - Uji kondisi kandidat cukup dan tidak cukup.

   *Output:* Daftar vendor valid.
5. **Fase 5 — Ranking workflow**
   - Implementasi bobot default.
   - Implementasi bobot yang dapat diubah pengguna.
   - Implementasi feature normalization.
   - Integrasi Model 2.
   - Freeze top 3.
   - Uji invariant ranking.

   *Output:* Maksimal tiga vendor dengan urutan final.
6. **Fase 6 — Enrichment dan shipment**
   - Integrasi Google Places.
   - Integrasi pencarian website dan ekstraksi produk.
   - Implementasi district-code mapping.
   - Implementasi shipment adapter.
   - Implementasi concurrency dan timeout.
   - Implementasi provenance dan penyimpanan hasil.

   *Output:* Data tambahan dan ongkos kirim yang berhasil diperoleh.
7. **Fase 7 — LangGraph dan Gemini synthesis**
   - Integrasi seluruh node.
   - Definisikan state dan conditional edges.
   - Implementasi parallel enrichment.
   - Implementasi prompt dan structured output.
   - Implementasi error handling.
   - Implementasi response builder.

   *Output:* Workflow rekomendasi end-to-end.
8. **Fase 8 — Testing dan deployment**
   - Unit testing.
   - Integration testing.
   - End-to-end testing.
   - Pengujian kegagalan provider.
   - Pengujian kuota dan concurrency.
   - Deployment ke Hugging Face Spaces.
   - Pengujian dari frontend.

   *Output:* API rekomendasi yang siap diintegrasikan.

## **13.1 Pembagian pekerjaan tim**

Berdasarkan struktur tim proyek yang pernah kamu tetapkan, yaitu dua Data Scientist, dua AI Engineer, dan satu Fullstack Developer, pembagiannya dapat dibuat seperti ini.&#x20;

| Peran               | Fokus utama                                                                                    |
| ------------------- | ---------------------------------------------------------------------------------------------- |
| Data Scientist 1    | Dataset vendor, cleaning, label, validasi kualitas data                                        |
| Data Scientist 2    | Feature engineering, Model 1, Model 2, evaluasi                                                |
| AI Engineer 1       | FastAPI, LangGraph, state, workflow, integrasi model                                           |
| AI Engineer 2       | Gemini, enrichment tools, website extraction, Places, shipment orchestration                   |
| Fullstack Developer | MongoDB integration, endpoint contract, frontend, integrasi dan deployment bersama AI Engineer |

Pembagian ini bukan berarti tiap orang bekerja terisolasi. Misalnya, Data Scientist perlu menyepakati format input fitur dengan AI Engineer sebelum artefak `.joblib` dibuat.

# **14. Strategi testing dan kriteria keberhasilan**

Kita perlu mendefinisikan kriteria keberhasilan sebelum implementasi agar tidak hanya menguji apakah API berhasil mengembalikan JSON.

| Area          | Skenario pengujian              | Kriteria                                    |
| ------------- | ------------------------------- | ------------------------------------------- |
| Input         | Bobot tidak berjumlah 1         | Ditolak atau dinormalisasi sesuai kontrak   |
| Retrieval     | Data internal mencukupi         | Tidak perlu fallback                        |
| Retrieval     | Data internal tidak mencukupi   | Fallback dijalankan                         |
| Deduplication | Vendor muncul dari dua sumber   | Hanya satu identitas vendor                 |
| Curation      | Vendor invalid                  | Tidak masuk kandidat ranking                |
| Ranking       | Preferensi berubah              | Skor dan urutan dapat berubah sesuai bobot  |
| Ranking       | Enrichment selesai              | Rank tetap identik                          |
| Product       | Harga tidak ditemukan           | Harga `null`, status `not_found`            |
| Shipment      | Berat tidak tersedia            | `skipped`                                   |
| Shipment      | Nilai barang tidak tersedia     | `skipped`                                   |
| Shipment      | API gagal                       | Rekomendasi tetap tersedia                  |
| Enrichment    | Website timeout                 | Task lain tetap berjalan                    |
| Gemini        | Sumber tidak memiliki informasi | Tidak mengarang informasi                   |
| Response      | Enrichment sebagian gagal       | `partial_success` jika rekomendasi tersedia |

Salah satu tes yang wajib adalah **ranking invariance test**: bandingkan vendor ID, rank, dan ranking score sebelum serta sesudah enrichment. Hasilnya harus sama.

# **15. Keputusan yang masih perlu difinalisasi**

Blueprint ini sudah memberikan arah implementasi, tetapi ada beberapa detail yang perlu dikunci sebelum kita mulai menulis kode.

| Prioritas | Hal yang perlu dipastikan | Rekomendasi                                                                                        |
| --------- | ------------------------- | -------------------------------------------------------------------------------------------------- |
| Tinggi    | Sumber `item_value`       | Ambil dari total harga produk terverifikasi × kuantitas. Jika tidak ditemukan, shipment `skipped`. |
| Tinggi    | Sumber berat produk       | Gunakan berat terverifikasi dari katalog atau input pengguna. Jika tidak ada, shipment `skipped`.  |
| Tinggi    | Semantik label Model 1    | Konfirmasi arti nilai `keakuratan` sebelum training.                                               |
| Tinggi    | Bobot ranking             | Tetapkan rumus normalisasi jarak, rating, dan review count.                                        |
| Menengah  | Batas kandidat retrieval  | Tentukan jumlah kandidat internal dan eksternal yang diproses sebelum kurasi.                      |
| Menengah  | Provider district mapping | Tentukan provider dan format kode administratif yang kompatibel dengan shipment API.               |
| Menengah  | Freshness data            | Tetapkan masa berlaku harga, stok, detail bisnis, dan shipping quote.                              |

Ada satu koreksi penting terhadap kontrak input sebelumnya: `item_value` sebaiknya tidak menjadi angka wajib yang selalu dikirim frontend. Kita dapat menjadikannya opsional, lalu backend menghitungnya dari harga produk yang terverifikasi:

\\[ V\_{\text{total}}=P\_{\text{unit}}\times Q \\]

Jika harga belum ditemukan dan provider mewajibkan `item_value`, shipment dilewati. Jangan mengisi dengan angka asumsi.

## **16. Urutan implementasi yang saya sarankan**

Jangan langsung membuat semua agent dan tools. Kita mulai dari kontrak dan fondasi, lalu membangun workflow secara bertahap:

**Tahap pertama yang akan dikerjakan**

Prioritas 1

**Contract & Foundation Design**

1. Finalisasi `UserRequestSchema`.
2. Finalisasi `VendorSchema` dan kategori produk.
3. Finalisasi `EnrichmentSchema`.
4. Finalisasi `ShippingRequestSchema` dan `ShippingResponseSchema`.
5. Finalisasi `RecommendationResponseSchema`.
6. Definisikan MongoDB collections dan indeks.
7. Definisikan interface Model 1 dan Model 2.

   **Output tahap pertama:** dokumen kontrak teknis yang bisa digunakan bersama oleh Data Scientist, AI Engineer, dan Fullstack Developer.

Setelah itu kita implementasikan retrieval dan model inference tanpa Gemini terlebih dahulu. Jika bagian deterministik sudah stabil, baru kita integrasikan LangGraph, Gemini, dan enrichment tools.

**Saran saya:** jadikan dokumen blueprint ini sebagai *master implementation plan*, lalu pecah menjadi dokumen teknis per fase. Dengan begitu, prompt dan konteks LangChain nantinya dibangun berdasarkan kontrak yang sudah jelas, bukan sebaliknya.