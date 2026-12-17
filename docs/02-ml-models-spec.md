# 02 — ML Models Specification (Model 1 & Model 2)

Dokumen ini menjadi kontrak teknis bersama antara **Data Scientist** (pembuat artefak `.joblib`) dan **AI Engineer** (pembuat `curation_service.py` dan `ranking_service.py`).

---

## 1. Model 1 — Vendor Curation (`models/curation/firaza_vendor_classifier.joblib`)

### 1.1 Tujuan & Output
Model 1 (`models/curation/firaza_vendor_classifier.joblib`) bertugas pada **tahap awal filtering/kurasi vendor** (termasuk kandidat dari Google Maps fallback maupun database internal) untuk mengklasifikasikan apakah pasangan `(vendor, category)` layak masuk kandidat rekomendasi.

Pemetaan label `keakuratan` dari dataset ke status sistem:

| Nilai `keakuratan` | Status (`CurationStatus`) | Perlakuan Workflow |
| :--- | :--- | :--- |
| `1` (`1.0`) | `VALID` | Lolos ke tahap Model 2 (Ranking) |
| `0.5` | `UNCERTAIN` | **Tidak otomatis dianggap `VALID`**; disimpan ke `vendor_curation` untuk evaluasi |
| `0` (`0.0`) | `INVALID` | Ditolak; tidak masuk ke tahap ranking |

Output inferensi per vendor harus direkam dalam format:

```json
{
  "vendor_id": "vendor_001",
  "category": "sarung",
  "status": "VALID",
  "confidence": 0.95,
  "model_version": "1.0.0",
  "evaluated_at": "2026-12-16T10:00:00Z"
}
```

> **Aturan konteks kategori:** Status kurasi selalu terikat pada `(vendor_id, category)`. Vendor yang `VALID` untuk kategori `sarung` belum tentu `VALID` untuk `kardus`.

### 1.2 Kontrak Fitur & Penanganan Kandidat Eksternal (Google Maps)

Dataset internal awal (120 vendor) dan hasil Google Places API memiliki kelengkapan kolom yang berbeda. Untuk mencegah error *feature mismatch* saat inferensi:

1. **Pipeline di dalam `models/curation/firaza_vendor_classifier.joblib`:**
   - Seluruh transformasi teks, *encoding* kategori, dan *imputation* (`SimpleImputer`) dibungkus di dalam `.joblib` agar `curation_service.py` cukup mengirim *dictionary/DataFrame* fitur mentah yang seragam.
   - `app/models/model_loader.py` membaca path dari `settings.curation_model_path` (default: `models/curation/firaza_vendor_classifier.joblib`).
2. **Standarisasi Input Fitur (`CurationFeatureInput`):**
   - Data Scientist wajib mendokumentasikan daftar kolom persis di metadata `model_registry` saat mengekspor `.joblib`.
   - Untuk kandidat dari **Google Maps fallback** yang tidak memiliki atribut internal dataset:
     - Isi field yang tidak tersedia dari Google Places dengan `None` / nilai default terdefinisi (ditangani oleh *imputer* pipeline), **atau**
     - Jika fitur inti Model 1 tidak dapat dipenuhi sama sekali oleh Google Places, terapkan *external fallback pre-curation rule* (berbasis kecocokan `types`/nama kategori Google Places + `business_status == "OPERATIONAL"`) lalu tandai `model_version: "external-rule-v1"` agar tetap dapat diaudit.
3. **Model Loader saat Startup (`app/models/model_loader.py`):**
   - Muat `.joblib` satu kali saat FastAPI startup (`lifespan`), bukan per request.
   - Expose versi aktif melalui `GET /api/v1/models`.

---

## 2. Model 2 — Vendor Ranking CBF (`models/ranking-cbf/vendor_cbf_artifact.joblib`)

Model 2 (`models/ranking-cbf/vendor_cbf_artifact.joblib`) menggunakan pendekatan **Content-Based Filtering (CBF)** yang dipadukan dengan skoring fitur & bobot preferensi pengguna. Model ini hanya memproses vendor berstatus **`VALID`** dan menghasilkan urutan maksimal **3 vendor terbaik (`top_k <= 3`)**.

### 2.1 Bobot Preferensi Pengguna

| Fitur | Bobot Default | Sumber Perubahan |
| :--- | :---: | :--- |
| `distance` (Jarak) | `0.40` | `request.weights.distance` |
| `rating` (Rating Bayes) | `0.30` | `request.weights.rating` |
| `review_count` (Log ulasan) | `0.30` | `request.weights.review_count` |
| **Total** | **`1.00`** | Divalidasi oleh `RankingWeights` |

Jika pengguna mengirim bobot kustom, `UserRequestSchema` menolak input bila total bobot $\neq 1.0$ (toleransi floating point `1e-4`).

### 2.2 Rumus Normalisasi Fitur (Skala `[0.0, 1.0]`)

Semua komponen fitur dinormalisasi ke rentang `[0.0, 1.0]` sebelum dikalikan bobot:

#### A. Skor Jarak ($S_{\text{dist}}$)
Semakin dekat dengan lokasi device user, semakin tinggi skor:

$$S_{\text{dist}} = \max\left(0.0, \; 1.0 - \frac{d_{\text{km}}}{d_{\max}}\right)$$

- $d_{\text{km}}$: jarak Haversine atau MongoDB `$geoNear` antara `user_location` dan lokasi vendor.
- $d_{\max}$: `request.max_distance_km` (jika $d_{\text{km}} > d_{\max}$, skor menjadi `0.0`).

#### B. Skor Rating ($S_{\text{rating}}$) dengan *Bayesian Smoothing*
Menghindari vendor dengan 1 ulasan bintang 5 mengalahkan vendor berpengalaman dengan banyak ulasan:

$$R_{\text{Bayes}} = \frac{v}{v + m} R + \frac{m}{v + m} C$$

$$S_{\text{rating}} = \frac{R_{\text{Bayes}}}{5.0}$$

- $R$: rating vendor (`0.0`–`5.0`). Jika `rating` adalah `None`, gunakan $R = C$.
- $v$: `review_count` vendor. Jika `None`, gunakan $v = 0$ (sehingga $R_{\text{Bayes}} = C$).
- $C$: rata-rata rating populasi vendor di dataset (mis. disimpan di artefak `vendor_cbf_artifact.joblib` / `model_registry`, fallback `4.0` jika belum ada statistik).
- $m$: parameter smoothing minimum ulasan (mis. `10` atau sesuai kalibrasi dataset).

#### C. Skor Jumlah Ulasan ($S_{\text{reviews}}$)
Menggunakan transformasi logaritmik agar angka ekstrem tidak mendominasi:

$$S_{\text{reviews}} = \begin{cases} 0.0 & \text{jika } v_{\max} = 0 \text{ atau } v \le 0 \\ \dfrac{\ln(1 + v)}{\ln(1 + v_{\max})} & \text{selain itu} \end{cases}$$

- $v_{\max}$: maksimum `review_count` pada himpunan kandidat yang sedang di-ranking (atau nilai referensi skala atas yang disimpan di artefak ranking). Hasil di-*clamp* pada `[0.0, 1.0]`.

#### D. Skor Akhir & Tie-Breaking

$$\text{Score} = w_{\text{dist}} S_{\text{dist}} + w_{\text{rating}} S_{\text{rating}} + w_{\text{reviews}} S_{\text{reviews}}$$

Jika terjadi nilai `Score` identik, *tie-breaker* deterministik berurutan adalah:
1. `distance_km` lebih kecil,
2. `review_count` lebih besar,
3. `vendor_id` leksikografis menaik (menjamin hasil selalu deterministik).

### 2.3 Peran `models/ranking-cbf/vendor_cbf_artifact.joblib`
Artefak `models/ranking-cbf/vendor_cbf_artifact.joblib` (dimuat via `settings.ranking_model_path` di `app/models/model_loader.py`) menyediakan komponen Content-Based Filtering (CBF) dan/atau parameter kalibrasi populasi (`C`, `m`, `v_max_ref`, vectorizer/similarity):
- `ranking_service.py` menggabungkan skor kecocokan konten CBF dengan bobot dinamis pengguna (`w_dist`, `w_rating`, `w_reviews`) secara deterministik di Python.
- Sebelum integrasi penuh di Fase 3, inspeksi skema isi `firaza_vendor_classifier.joblib` dan `vendor_cbf_artifact.joblib` menggunakan `joblib.load()` untuk memastikan kontrak input fitur yang tepat.

---

## 3. Ranking Freeze & Invariant Check

Setelah `rank_vendors` selesai:
1. Node `freeze_recommendations` memotong daftar menjadi maksimal `top_k` ($\le 3$) dan menetapkan `rank` (`1, 2, 3`) serta `ranking_score`.
2. Seluruh node berikutnya (`enrich_vendors`, `validate_enrichment`, `synthesize_response`) hanya membaca `selected_vendors` secara *read-only* dan menambahkan data pada struktur enrichment terpisah.
3. Sebelum `build_response`, validator wajib berikut harus lulus:

```python
def validate_ranking_invariant(
    selected_vendors: list[dict],
    enriched_vendors: list[dict],
) -> None:
    expected = [(v["vendor_id"], v["rank"], v["ranking_score"]) for v in selected_vendors]
    actual = [(v["vendor_id"], v["rank"], v["ranking_score"]) for v in enriched_vendors]
    if expected != actual:
        raise ValueError("Invariant violated: recommendation order or score was modified after freeze")
```
