"""Service ranking Model 2 (Content-Based Filtering + bobot preferensi user).

Rumus mengikuti docs/02 §2.2 dan sepenuhnya deterministik di Python:
- Jarak:        S_dist = max(0, 1 - d_km / d_max)
- Rating Bayes: S_rating = ((v/(v+m)) * R + (m/(v+m)) * C) / 5
- Jumlah ulasan: S_reviews = ln(1+v) / ln(1+v_max)
- Skor akhir:   w_dist*S_dist + w_rating*S_rating + w_reviews*S_reviews

Tie-break: jarak lebih kecil, review_count lebih besar, vendor_id menaik.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from app.models.model_loader import ModelLoader, model_loader
from app.schemas.request import RankingWeights
from app.utils.distance import haversine_km

RATING_FALLBACK_C = 4.0
SMOOTHING_FALLBACK_M = 10.0
MAX_TOP_K = 3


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

        ``query_text`` (opsional) hanya menambahkan metadata
        ``score_breakdown.content_similarity`` dari artefak CBF; ia tidak
        mengubah urutan karena kontrak bobot tidak memiliki komponen konten.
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

        scored = [
            self.score_candidate(
                candidate,
                weights=weights,
                max_distance_km=max_distance_km,
                user_location=user_location,
                review_count_max=review_count_max,
            )
            for candidate in rows
        ]

        def sort_key(row: RankedVendor) -> tuple[float, float, float, str]:
            # Skor tertinggi dulu; tie-break: jarak kecil, review banyak, id naik.
            distance = row.distance_km if row.distance_km is not None else float("inf")
            review_count = row.breakdown["review_count"]
            return (-row.ranking_score, distance, -review_count, row.vendor_id)

        scored.sort(key=sort_key)
        frozen = scored[:top_k]
        for position, row in enumerate(frozen, start=1):
            row.rank = position
            if query_text:
                row.breakdown["content_similarity"] = self.content_similarity(
                    query_text, row.vendor_id
                )
        return frozen

    # -------------------------------------------------------- content-based
    def content_similarity(
        self, query_text: str, vendor_id: str
    ) -> Optional[float]:
        """Cosine similarity teks query terhadap profil vendor di artefak CBF.

        Nilai ini adalah metadata pendukung; skor akhir tetap memakai rumus
        bobot resmi (tidak ada bobot konten pada kontrak ``RankingWeights``).
        """
        if not query_text or not vendor_id:
            return None
        try:
            artifact = self._loader.ranking
            vendors_df = artifact["vendors_df"]
            matches = vendors_df.index[vendors_df["id"] == vendor_id].tolist()
            if not matches:
                return None
            from sklearn.metrics.pairwise import cosine_similarity

            query_vector = artifact["vectorizer"].transform([query_text])
            row_vector = artifact["tfidf_matrix"][matches[0]]
            score = cosine_similarity(query_vector, row_vector)[0][0]
            return round(float(score), 6)
        except Exception:  # artefak tidak siap -> metadata opsional
            return None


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
