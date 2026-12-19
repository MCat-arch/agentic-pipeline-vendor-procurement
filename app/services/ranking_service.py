"""Service ranking Model 2 (Hybrid Content-Based Filtering + bobot user).

Dua mode deterministik:

- Tanpa ``query_text``: rumus fitur dasar docs/02 (jarak, rating Bayes,
  jumlah ulasan) dengan bobot preferensi pengguna.
- Dengan ``query_text``: Model 2 CBF artefak ``vendor_cbf_artifact.joblib``
  dipakai untuk menentukan urutan. Skor hybrid menggabungkan relevansi teks
  TF-IDF (cosine similarity terhadap ``text_profile`` vendor), komponen jarak
  log, rating Bayes, dan log jumlah ulasan. Bobot pengguna diskalakan ke 70%
  dan relevansi konten CBF mendapat 30%; penalti 0.5 dikenakan pada vendor
  yang memuat kata blacklist artefak kecuali pengguna memintanya.

Tie-break: jarak lebih kecil, review_count lebih besar, vendor_id menaik.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from app.models.model_loader import ModelLoader, model_loader
from app.schemas.request import RankingWeights
from app.utils.distance import haversine_km

RATING_FALLBACK_C = 4.0
SMOOTHING_FALLBACK_M = 10.0
MAX_TOP_K = 3
CONTENT_RELEVANCE_WEIGHT = 0.30
USER_WEIGHT_SCALE = 0.70
USED_PENALTY_FALLBACK = 0.50
DEFAULT_NEGATIVE_USED_TERMS = ("bekas", "loak", "daur ulang", "rokok", "rongsok")


@dataclass
class RankedVendor:
    """Satu baris hasil ranking (belum termasuk data enrichment)."""

    vendor_id: str
    rank: int
    ranking_score: float
    distance_km: Optional[float]
    rating_score: float
    review_score: float
    distance_score: float
    breakdown: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "vendor_id": self.vendor_id,
            "rank": self.rank,
            "ranking_score": self.ranking_score,
            "distance_km": self.distance_km,
            "score_breakdown": self.breakdown,
        }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _clean_text(value: Any) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", str(value or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def _candidate_id(candidate: Mapping[str, Any]) -> str:
    vendor_id = candidate.get("vendor_id") or candidate.get("id")
    if not vendor_id:
        raise ValueError("Kandidat wajib memiliki 'vendor_id' atau 'id'")
    return str(vendor_id)


def _candidate_distance(
    candidate: Mapping[str, Any], user_location: Mapping[str, float] | None
) -> Optional[float]:
    """Jarak km: utamakan hasil geoNear, lalu Haversine dari koordinat vendor."""
    for key in ("distance_km", "jarak"):
        value = candidate.get(key)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                continue

    location = candidate.get("location") or {}
    lat = location.get("latitude", candidate.get("latitude"))
    lon = location.get("longitude", candidate.get("longitude"))
    if user_location and lat is not None and lon is not None:
        return haversine_km(
            float(user_location["latitude"]),
            float(user_location["longitude"]),
            float(lat),
            float(lon),
        )
    return None


class RankingService:
    """Menghitung skor, mengurutkan, dan membekukan Top-3 vendor."""

    def __init__(self, loader: ModelLoader | None = None) -> None:
        self._loader = loader or model_loader
        self._artifact_index: Optional[dict[str, int]] = None

    @property
    def model_version(self) -> Optional[str]:
        """Versi artefak Model 2, atau ``None`` bila artefak tidak termuat."""
        if not self._loader.ranking_ready:
            return None
        return self._loader.ranking_metadata().get("model_version")

    # ------------------------------------------------------------ calibration
    def _params(self) -> tuple[float, float]:
        try:
            params = self._loader.ranking.get("bayesian_params", {})
        except Exception:  # model gagal dimuat -> fallback deterministik
            return RATING_FALLBACK_C, SMOOTHING_FALLBACK_M
        return (
            float(params.get("C", RATING_FALLBACK_C)),
            float(params.get("m", SMOOTHING_FALLBACK_M)),
        )

    def bayesian_rating(self, candidate: Mapping[str, Any]) -> float:
        """Rating Bayes ``R_bayes`` (belum dinormalisasi ke 0..1)."""
        c, m = self._params()
        raw_rating = candidate.get("review")
        rating = float(c) if raw_rating is None else float(raw_rating)
        rating = _clamp(rating, 0.0, 5.0)
        count_raw = candidate.get("review_count")
        v = max(0.0, float(count_raw)) if count_raw is not None else 0.0
        return (v / (v + m)) * rating + (m / (v + m)) * c

    # ---------------------------------------------------------------- scoring
    def score_candidate(
        self,
        candidate: Mapping[str, Any],
        *,
        weights: RankingWeights,
        max_distance_km: float,
        user_location: Mapping[str, float] | None = None,
        review_count_max: Optional[float] = None,
    ) -> RankedVendor:
        distance_km = _candidate_distance(candidate, user_location)
        if distance_km is None:
            # Data jarak tidak tersedia: jangan mengarang kedekatan.
            distance_score = 0.0
        else:
            distance_score = _clamp(1.0 - (distance_km / max_distance_km))

        bayes = self.bayesian_rating(candidate)
        rating_score = _clamp(bayes / 5.0)

        count_raw = candidate.get("review_count")
        v = max(0.0, float(count_raw)) if count_raw is not None else 0.0
        v_max = review_count_max if review_count_max is not None else v
        if v_max <= 0 or v <= 0:
            review_score = 0.0
        else:
            review_score = _clamp(math.log1p(v) / math.log1p(v_max))

        score = _clamp(
            weights.distance * distance_score
            + weights.rating * rating_score
            + weights.review_count * review_score
        )

        return RankedVendor(
            vendor_id=_candidate_id(candidate),
            rank=0,
            ranking_score=round(score, 6),
            distance_km=None if distance_km is None else round(distance_km, 3),
            rating_score=rating_score,
            review_score=review_score,
            distance_score=distance_score,
            breakdown={
                "bayesian_rating": round(bayes, 6),
                "review_count": v,
                "review_count_max": v_max,
                "weights": weights.model_dump(),
                "max_distance_km": max_distance_km,
            },
        )

    def rank(
        self,
        candidates: Iterable[Mapping[str, Any]],
        *,
        weights: RankingWeights,
        max_distance_km: float,
        user_location: Mapping[str, float] | None = None,
        top_k: int = MAX_TOP_K,
        query_text: Optional[str] = None,
    ) -> list[RankedVendor]:
        """Skor semua kandidat lalu kembalikan maksimal ``top_k`` (<=3) terurut.

        Bila ``query_text`` tersedia dan artefak CBF termuat, skor hybrid CBF
        menggantikan skor fitur dasar dan menentukan urutan ranking. Bila
        artefak tidak tersedia, service tetap deterministik dengan fallback
        skor fitur dasar.
        """
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k harus 1..{MAX_TOP_K}")

        rows = list(candidates)
        if not rows:
            return []

        counts = [
            max(0.0, float(c.get("review_count")))
            for c in rows
            if c.get("review_count") is not None
        ]
        review_count_max = max(counts) if counts else 0.0

        paired = [
            (
                self.score_candidate(
                    candidate,
                    weights=weights,
                    max_distance_km=max_distance_km,
                    user_location=user_location,
                    review_count_max=review_count_max,
                ),
                candidate,
            )
            for candidate in rows
        ]
        scored = [row for row, _ in paired]

        if query_text:
            cbf_applied = self._apply_hybrid_cbf(
                paired, weights=weights, query_text=query_text
            )
            if not cbf_applied:
                for row in scored:
                    row.breakdown["content_similarity"] = None
                    row.breakdown["scoring_mode"] = "weighted_base_cbf_unavailable"

        def sort_key(row: RankedVendor) -> tuple[float, float, float, str]:
            # Skor tertinggi dulu; tie-break: jarak kecil, review banyak, id naik.
            distance = row.distance_km if row.distance_km is not None else float("inf")
            review_count = row.breakdown["review_count"]
            return (-row.ranking_score, distance, -review_count, row.vendor_id)

        scored.sort(key=sort_key)
        frozen = scored[:top_k]
        for position, row in enumerate(frozen, start=1):
            row.rank = position
        return frozen

    # -------------------------------------------------------- content-based
    def _artifact_index_map(self, artifact: Mapping[str, Any]) -> dict[str, int]:
        if self._artifact_index is None:
            vendors_df = artifact["vendors_df"]
            self._artifact_index = {
                str(vendor_id): position
                for position, vendor_id in enumerate(vendors_df["id"].tolist())
            }
        return self._artifact_index

    @staticmethod
    def _candidate_profile(candidate: Mapping[str, Any]) -> str:
        nama = str(candidate.get("nama_toko") or "")
        tipe = str(candidate.get("tipe_toko") or "")
        keyword = str(candidate.get("keyword") or "")
        # Artefak CBF mengulang nama, tipe, dan kategori dua kali pada profil.
        return _clean_text(f"{nama} {nama} {tipe} {tipe} {keyword} {keyword}")

    def _candidate_vector(
        self,
        artifact: Mapping[str, Any],
        vendor_id: str,
        candidate: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        index = self._artifact_index_map(artifact).get(vendor_id)
        if index is not None:
            return artifact["tfidf_matrix"][index]
        if not candidate:
            return None
        profile = self._candidate_profile(candidate)
        if not profile:
            return None
        return artifact["vectorizer"].transform([profile])

    def _raw_content_similarity(
        self,
        query_text: str,
        vendor_id: str,
        candidate: Optional[Mapping[str, Any]] = None,
    ) -> Optional[float]:
        if not query_text or not vendor_id:
            return None
        query = _clean_text(query_text)
        if not query:
            return None
        try:
            artifact = self._loader.ranking
            row_vector = self._candidate_vector(artifact, vendor_id, candidate)
            if row_vector is None:
                return None
            from sklearn.metrics.pairwise import cosine_similarity

            query_vector = artifact["vectorizer"].transform([query])
            score = float(cosine_similarity(query_vector, row_vector)[0][0])
            return max(0.0, min(1.0, score))
        except Exception:  # artefak tidak siap -> metadata opsional
            return None

    def content_similarity(
        self,
        query_text: str,
        vendor_id: str,
        candidate: Optional[Mapping[str, Any]] = None,
    ) -> Optional[float]:
        """Cosine similarity teks query terhadap profil vendor (artefak CBF)."""
        score = self._raw_content_similarity(query_text, vendor_id, candidate)
        return None if score is None else round(score, 6)

    def _apply_hybrid_cbf(
        self,
        paired: list[tuple[RankedVendor, Mapping[str, Any]]],
        *,
        weights: RankingWeights,
        query_text: str,
    ) -> bool:
        """Terapkan formula Hybrid CBF artefak ke seluruh kandidat."""
        try:
            artifact = self._loader.ranking
            if artifact.get("tfidf_matrix") is None:
                return False
        except Exception:
            return False

        # 1. Relevansi teks TF-IDF, dinormalisasi terhadap kandidat terbaik.
        raw_sims = [
            self._raw_content_similarity(query_text, row.vendor_id, candidate)
            for row, candidate in paired
        ]
        max_sim = max((value for value in raw_sims if value is not None), default=0.0)
        text_scores = [
            (value / max_sim) if value is not None and max_sim > 0 else 0.0
            for value in raw_sims
        ]

        # 2. Jarak log-scaled (mirror HybridCBFModel training).
        log_distances: list[Optional[float]] = [
            None if row.distance_km is None else math.log1p(max(0.0, row.distance_km))
            for row, _ in paired
        ]
        finite_logs = [value for value in log_distances if value is not None]
        if finite_logs:
            ld_min, ld_max = min(finite_logs), max(finite_logs)
            ld_span = ld_max - ld_min
            distance_scores = [
                0.0
                if value is None
                else (1.0 if ld_span <= 1e-12 else _clamp(1.0 - (value - ld_min) / ld_span))
                for value in log_distances
            ]
        else:
            distance_scores = [0.0 for _ in paired]

        # 3. Kualitas: rating Bayes + log jumlah ulasan.
        bayes_values = [float(row.breakdown.get("bayesian_rating", 0.0)) for row, _ in paired]
        if bayes_values:
            b_min, b_max = min(bayes_values), max(bayes_values)
            span = b_max - b_min
            bayes_scores = [
                0.0 if span <= 1e-12 else _clamp((value - b_min) / span)
                for value in bayes_values
            ]
        else:
            bayes_scores = []
        log_reviews = [
            math.log1p(max(0.0, float(row.breakdown.get("review_count", 0.0))))
            for row, _ in paired
        ]
        max_log_review = max(log_reviews, default=0.0)
        review_scores = [
            (value / max_log_review) if max_log_review > 0 else 0.0
            for value in log_reviews
        ]

        # 4. Penalti kata blacklist artefak (kecuali pengguna memintanya).
        raw_terms = artifact.get("blacklist_keywords") or list(DEFAULT_NEGATIVE_USED_TERMS)
        negative_terms = [str(term).strip().lower() for term in raw_terms if str(term).strip()]
        query_lower = str(query_text).lower()
        wants_used = any(term in query_lower for term in negative_terms)
        used_penalty = float(artifact.get("used_penalty", USED_PENALTY_FALLBACK))

        for index, (row, candidate) in enumerate(paired):
            candidate_text = " ".join(
                str(candidate.get(key) or "")
                for key in ("nama_toko", "tipe_toko", "keyword")
            ).lower()
            is_used = any(term in candidate_text for term in negative_terms)
            penalty = used_penalty if (is_used and not wants_used) else 0.0

            s_text = _clamp(text_scores[index])
            s_dist = _clamp(distance_scores[index])
            s_bayes = _clamp(bayes_scores[index])
            s_reviews = _clamp(review_scores[index])
            user_score = (
                weights.distance * s_dist
                + weights.rating * s_bayes
                + weights.review_count * s_reviews
            )
            old_score = row.ranking_score
            hybrid_score = _clamp(
                USER_WEIGHT_SCALE * user_score
                + CONTENT_RELEVANCE_WEIGHT * s_text
                - penalty
            )

            row.distance_score = s_dist
            row.rating_score = s_bayes
            row.review_score = s_reviews
            row.ranking_score = round(hybrid_score, 6)
            row.breakdown.update(
                {
                    "content_similarity": (
                        None if raw_sims[index] is None else round(raw_sims[index], 6)
                    ),
                    "content_relevance_score": round(s_text, 6),
                    "cbf_distance_score": round(s_dist, 6),
                    "cbf_rating_score": round(s_bayes, 6),
                    "cbf_review_score": round(s_reviews, 6),
                    "cbf_user_score": round(user_score, 6),
                    "content_penalty": round(penalty, 6),
                    "content_weight": CONTENT_RELEVANCE_WEIGHT,
                    "user_weight_scale": USER_WEIGHT_SCALE,
                    "weighted_base_score": old_score,
                    "scoring_mode": "hybrid_cbf",
                }
            )
        return True


def freeze_recommendations(
    ranked: Sequence[RankedVendor | Mapping[str, Any]],
    top_k: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Kunci urutan final: potong ke ``top_k`` (<=3) dan simpan skor.

    Menerima objek ``RankedVendor`` maupun dict hasil node ``rank_vendors``.
    Urutan masukan dipertahankan; ``rank`` dimulai dari 1. Node setelah freeze
    hanya boleh membaca struktur ini (``vendor_id``, ``rank``, ``ranking_score``).
    """
    if top_k is not None and not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k harus 1..{MAX_TOP_K}")
    selected = list(ranked[:top_k]) if top_k is not None else list(ranked)

    def field(row: RankedVendor | Mapping[str, Any], name: str) -> Any:
        if isinstance(row, Mapping):
            return row[name]
        return getattr(row, name)

    return [
        {
            "vendor_id": field(row, "vendor_id"),
            "rank": position,
            "ranking_score": field(row, "ranking_score"),
        }
        for position, row in enumerate(selected, start=1)
    ]


def validate_ranking_invariant(
    selected_vendors: Sequence[Mapping[str, Any]],
    enriched_vendors: Sequence[Mapping[str, Any]],
) -> None:
    """Pastikan enrichment tidak mengubah urutan/skor (docs/02 §3)."""

    def signature(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, int, float]]:
        result = []
        for row in rows:
            vendor_id = row.get("vendor_id") or row.get("id")
            result.append(
                (str(vendor_id), int(row["rank"]), round(float(row["ranking_score"]), 6))
            )
        return result

    expected = signature(selected_vendors)
    actual = signature(enriched_vendors)
    if expected != actual:
        raise ValueError(
            "Invariant violated: recommendation order or score was modified after freeze"
        )
