import math

import pytest

from app.models.model_loader import ModelLoader
from app.schemas import RankingWeights
from app.services.ranking_service import (
    RATING_FALLBACK_C,
    SMOOTHING_FALLBACK_M,
    RankingService,
    freeze_recommendations,
    validate_ranking_invariant,
)
from app.utils.distance import haversine_km


@pytest.fixture(scope="module")
def ranking_loader():
    loader = ModelLoader()
    loader.load()
    assert loader.ranking_ready
    return loader


@pytest.fixture
def service(ranking_loader):
    return RankingService(ranking_loader)


def _manual_score(
    *,
    distance_km: float,
    max_distance_km: float,
    review: float | None,
    review_count: int | None,
    review_count_max: float,
    weights: RankingWeights,
    c: float = 4.7084,
    m: float = 11.0,
) -> float:
    s_dist = max(0.0, 1.0 - distance_km / max_distance_km)
    rating = c if review is None else max(0.0, min(5.0, review))
    v = 0.0 if review_count is None else max(0.0, float(review_count))
    bayes = (v / (v + m)) * rating + (m / (v + m)) * c
    s_rating = bayes / 5.0
    if review_count_max <= 0 or v <= 0:
        s_reviews = 0.0
    else:
        s_reviews = max(0.0, min(1.0, math.log1p(v) / math.log1p(review_count_max)))
    return weights.distance * s_dist + weights.rating * s_rating + weights.review_count * s_reviews


def test_score_matches_documented_formula(service):
    weights = RankingWeights()
    candidate = {"id": "V1", "review": 4.5, "review_count": 30, "distance_km": 5.0}
    ranked = service.rank(
        [candidate], weights=weights, max_distance_km=25.0, top_k=3
    )

    assert len(ranked) == 1
    row = ranked[0]
    expected = _manual_score(
        distance_km=5.0,
        max_distance_km=25.0,
        review=4.5,
        review_count=30,
        review_count_max=30,
        weights=weights,
    )
    assert row.ranking_score == pytest.approx(expected, abs=1e-6)
    assert row.vendor_id == "V1"
    assert row.rank == 1
    assert row.distance_score == pytest.approx(0.8)
    # Satu-satunya kandidat -> v_max = v -> skor ulasan = 1.0.
    assert row.review_score == pytest.approx(1.0)
    assert row.breakdown["bayesian_rating"] == pytest.approx(
        (30 / 41) * 4.5 + (11 / 41) * 4.7084, abs=1e-5
    )


def test_review_score_uses_candidate_set_max(service):
    weights = RankingWeights(distance=0.0, rating=0.0, review_count=1.0)
    candidates = [
        {"id": "big", "review": 5, "review_count": 100, "distance_km": 1.0},
        {"id": "small", "review": 5, "review_count": 1, "distance_km": 1.0},
    ]
    ranked = service.rank(candidates, weights=weights, max_distance_km=25.0)
    by_id = {row.vendor_id: row for row in ranked}

    assert by_id["big"].review_score == pytest.approx(1.0)
    assert by_id["small"].review_score == pytest.approx(math.log1p(1) / math.log1p(100), abs=1e-6)
    assert by_id["big"].ranking_score > by_id["small"].ranking_score
    assert by_id["big"].rank == 1


def test_missing_rating_and_review_count_use_contract_defaults(service):
    weights = RankingWeights(distance=0.0, rating=1.0, review_count=0.0)
    ranked = service.rank(
        [{"id": "new", "review": None, "review_count": None, "distance_km": 3.0}],
        weights=weights,
        max_distance_km=25.0,
    )
    row = ranked[0]
    assert row.breakdown["bayesian_rating"] == pytest.approx(4.7084, abs=1e-6)
    assert row.rating_score == pytest.approx(4.7084 / 5.0, abs=1e-6)
    assert row.review_score == 0.0
    assert row.ranking_score == pytest.approx(4.7084 / 5.0, abs=1e-6)


def test_distance_beyond_max_and_missing_distance_score_zero(service):
    weights = RankingWeights(distance=1.0, rating=0.0, review_count=0.0)
    ranked = service.rank(
        [
            {"id": "far", "review": 5, "review_count": 10, "distance_km": 40.0},
            {"id": "none", "review": 5, "review_count": 10},
        ],
        weights=weights,
        max_distance_km=25.0,
    )
    assert all(row.distance_score == 0.0 for row in ranked)
    assert all(row.ranking_score == 0.0 for row in ranked)
    # Skor sama -> tie-break jarak: 40 km (finite) sebelum tanpa jarak (inf).
    assert [row.vendor_id for row in ranked] == ["far", "none"]


def test_distance_computed_with_haversine_from_coordinates(service):
    weights = RankingWeights(distance=1.0, rating=0.0, review_count=0.0)
    user_location = {"latitude": -7.2575, "longitude": 112.7521}
    candidate = {
        "id": "V1",
        "review": 5,
        "review_count": 10,
        "location": {"latitude": -7.2750, "longitude": 112.7800},
    }
    ranked = service.rank(
        [candidate],
        weights=weights,
        max_distance_km=25.0,
        user_location=user_location,
    )
    expected_distance = haversine_km(-7.2575, 112.7521, -7.2750, 112.7800)
    assert ranked[0].distance_km == pytest.approx(expected_distance, abs=0.001)
    assert ranked[0].distance_score == pytest.approx(1.0 - expected_distance / 25.0, abs=1e-4)


def test_custom_weights_change_order(service):
    candidates = [
        {"id": "dekat", "review": 3.5, "review_count": 5, "distance_km": 6.0},
        {"id": "jauh", "review": 5.0, "review_count": 200, "distance_km": 20.0},
    ]

    default_order = service.rank(
        candidates, weights=RankingWeights(), max_distance_km=25.0
    )
    assert [row.vendor_id for row in default_order] == ["jauh", "dekat"]

    distance_first = service.rank(
        candidates,
        weights=RankingWeights(distance=1.0, rating=0.0, review_count=0.0),
        max_distance_km=25.0,
    )
    assert [row.vendor_id for row in distance_first] == ["dekat", "jauh"]


def test_tie_break_distance_then_review_count_then_vendor_id(service):
    rating_only = RankingWeights(distance=0.0, rating=1.0, review_count=0.0)

    # Skor identik (rating None -> R_bayes = C). Jarak lebih kecil menang.
    by_distance = service.rank(
        [
            {"id": "A", "review": None, "review_count": 10, "distance_km": 5.0},
            {"id": "Z", "review": None, "review_count": 10, "distance_km": 2.0},
        ],
        weights=rating_only,
        max_distance_km=25.0,
    )
    assert [row.vendor_id for row in by_distance] == ["Z", "A"]

    # Jarak sama, skor identik -> review_count lebih besar menang.
    by_reviews = service.rank(
        [
            {"id": "A", "review": None, "review_count": 5, "distance_km": 2.0},
            {"id": "Z", "review": None, "review_count": 50, "distance_km": 2.0},
        ],
        weights=rating_only,
        max_distance_km=25.0,
    )
    assert [row.vendor_id for row in by_reviews] == ["Z", "A"]

    # Semua identik -> vendor_id leksikografis menaik.
    by_id = service.rank(
        [
            {"id": "B", "review": None, "review_count": 5, "distance_km": 2.0},
            {"id": "A", "review": None, "review_count": 5, "distance_km": 2.0},
        ],
        weights=rating_only,
        max_distance_km=25.0,
    )
    assert [row.vendor_id for row in by_id] == ["A", "B"]


def test_rank_is_deterministic_regardless_of_input_order(service):
    candidates = [
        {"id": "C", "review": 4.2, "review_count": 12, "distance_km": 4.0},
        {"id": "A", "review": 4.9, "review_count": 80, "distance_km": 9.0},
        {"id": "B", "review": 4.5, "review_count": 40, "distance_km": 6.0},
        {"id": "D", "review": 4.5, "review_count": 40, "distance_km": 6.0},
    ]
    forward = service.rank(candidates, weights=RankingWeights(), max_distance_km=25.0)
    reversed_order = service.rank(
        list(reversed(candidates)), weights=RankingWeights(), max_distance_km=25.0
    )
    assert [(r.vendor_id, r.rank, r.ranking_score) for r in forward] == [
        (r.vendor_id, r.rank, r.ranking_score) for r in reversed_order
    ]


def test_top_k_bounds_and_truncation(service):
    candidates = [
        {"id": f"V{i}", "review": 5.0, "review_count": i * 10, "distance_km": float(i)}
        for i in range(1, 6)
    ]
    ranked = service.rank(
        candidates, weights=RankingWeights(), max_distance_km=25.0, top_k=2
    )
    assert len(ranked) == 2
    assert [row.rank for row in ranked] == [1, 2]
    assert ranked[0].ranking_score >= ranked[1].ranking_score

    with pytest.raises(ValueError):
        service.rank(candidates, weights=RankingWeights(), max_distance_km=25.0, top_k=0)
    with pytest.raises(ValueError):
        service.rank(candidates, weights=RankingWeights(), max_distance_km=25.0, top_k=4)


def test_empty_candidates_returns_empty(service):
    assert service.rank([], weights=RankingWeights(), max_distance_km=25.0) == []


def test_candidate_without_id_is_rejected(service):
    with pytest.raises(ValueError):
        service.rank(
            [{"review": 4.0, "review_count": 3, "distance_km": 1.0}],
            weights=RankingWeights(),
            max_distance_km=25.0,
        )


def test_freeze_recommendations_truncates_and_sets_rank(service):
    candidates = [
        {"id": f"V{i}", "review": 4.0 + i / 10, "review_count": i * 5, "distance_km": float(6 - i)}
        for i in range(1, 6)
    ]
    ranked = service.rank(
        candidates, weights=RankingWeights(), max_distance_km=25.0, top_k=3
    )
    frozen = freeze_recommendations(ranked, top_k=2)

    assert [set(item) for item in frozen] == [
        {"vendor_id", "rank", "ranking_score"}
    ] * 2
    assert [item["rank"] for item in frozen] == [1, 2]
    assert frozen[0]["ranking_score"] >= frozen[1]["ranking_score"]

    with pytest.raises(ValueError):
        freeze_recommendations(ranked, top_k=4)


def test_validate_ranking_invariant_passes_and_detects_mutation(service):
    candidates = [
        {"id": "A", "review": 4.8, "review_count": 40, "distance_km": 2.0},
        {"id": "B", "review": 4.5, "review_count": 80, "distance_km": 5.0},
        {"id": "C", "review": 4.2, "review_count": 15, "distance_km": 1.0},
    ]
    frozen = freeze_recommendations(
        service.rank(candidates, weights=RankingWeights(), max_distance_km=25.0),
        top_k=3,
    )
    enriched = [{**item, "nama_toko": f"Toko {item['vendor_id']}"} for item in frozen]
    validate_ranking_invariant(frozen, enriched)  # tidak boleh melempar

    # Enrichment tidak boleh mengubah urutan atau skor.
    swapped = [enriched[1], enriched[0], enriched[2]]
    with pytest.raises(ValueError, match="Invariant violated"):
        validate_ranking_invariant(frozen, swapped)

    rescored = [dict(enriched[0], ranking_score=0.000001), *enriched[1:]]
    with pytest.raises(ValueError, match="Invariant violated"):
        validate_ranking_invariant(frozen, rescored)


def test_cbf_hybrid_scores_replace_base_and_expose_breakdown(service):
    candidates = [
        {"id": "VND-AE0E5F9E", "review": 4.5, "review_count": 30, "distance_km": 5.0},
        {"id": "VND-4503A2CB", "review": 4.8, "review_count": 60, "distance_km": 2.0},
    ]
    without_query = service.rank(
        candidates, weights=RankingWeights(), max_distance_km=25.0
    )
    with_query = service.rank(
        candidates,
        weights=RankingWeights(),
        max_distance_km=25.0,
        query_text="sarung katun murah",
    )

    assert all("content_similarity" not in r.breakdown for r in without_query)
    assert all("content_similarity" in r.breakdown for r in with_query)
    assert all(r.breakdown["scoring_mode"] == "hybrid_cbf" for r in with_query)
    assert [r.ranking_score for r in without_query] != [
        r.ranking_score for r in with_query
    ]
    for row in with_query:
        assert 0.0 <= row.ranking_score <= 1.0
        assert row.breakdown["content_similarity"] is not None
        assert 0.0 < row.breakdown["content_relevance_score"] <= 1.0
        assert row.breakdown["content_weight"] == 0.30
        assert "weighted_base_score" in row.breakdown

    # Vendor yang tidak ada di artefak -> metadata None, bukan error.
    assert service.content_similarity("sarung murah", "VND-TIDAK-ADA") is None


def test_hybrid_cbf_changes_ranking_order(service):
    weights = RankingWeights(distance=1.0, rating=0.0, review_count=0.0)
    candidates = [
        # Base score sama (jarak sama); tanpa query menang review_count.
        {"id": "VND-9CE339D5", "review": 5.0, "review_count": 2, "distance_km": 3.0},
        {"id": "VND-91D65687", "review": 4.9, "review_count": 190, "distance_km": 3.0},
    ]
    without_query = service.rank(
        candidates, weights=weights, max_distance_km=25.0
    )
    assert [r.vendor_id for r in without_query] == ["VND-91D65687", "VND-9CE339D5"]

    with_query = service.rank(
        candidates,
        weights=weights,
        max_distance_km=25.0,
        query_text="sarung sarung",
    )
    assert [r.vendor_id for r in with_query] == ["VND-9CE339D5", "VND-91D65687"]
    assert with_query[0].breakdown["content_relevance_score"] == 1.0
    assert with_query[0].ranking_score > with_query[1].ranking_score


def test_content_similarity_specific_vendor(service):
    score = service.content_similarity("sarung katun murah", "VND-AE0E5F9E")
    assert score is not None
    assert 0.0 < score <= 1.0


def test_content_similarity_supports_external_candidate_profile(service):
    score = service.content_similarity(
        "sarung murah",
        "gp-external",
        {
            "nama_toko": "Toko Sarung Murah",
            "tipe_toko": "Toko Pakaian",
            "keyword": "sarung",
        },
    )
    assert score is not None
    assert 0.0 < score <= 1.0


def test_bayesian_falls_back_when_ranking_artifact_missing(tmp_path):
    loader = ModelLoader(
        curation_path=str(tmp_path / "missing.joblib"),
        ranking_path=str(tmp_path / "missing.joblib"),
    )
    loader.load()
    service = RankingService(loader)

    assert service.bayesian_rating({"review": 5.0, "review_count": 0}) == pytest.approx(
        RATING_FALLBACK_C
    )
    expected = (20 / (20 + SMOOTHING_FALLBACK_M)) * 5.0 + (
        SMOOTHING_FALLBACK_M / (20 + SMOOTHING_FALLBACK_M)
    ) * RATING_FALLBACK_C
    assert service.bayesian_rating({"review": 5.0, "review_count": 20}) == pytest.approx(expected)
    # Ranking tetap berjalan deterministik dengan fallback C=4.0, m=10.
    ranked = service.rank(
        [{"id": "V1", "review": None, "review_count": None, "distance_km": 5.0}],
        weights=RankingWeights(),
        max_distance_km=25.0,
    )
    assert ranked[0].ranking_score == pytest.approx(
        0.4 * 0.8 + 0.3 * (4.0 / 5.0) + 0.3 * 0.0, abs=1e-6
    )


def test_weights_validation_rejects_bad_total():
    with pytest.raises(ValueError):
        RankingWeights(distance=0.5, rating=0.5, review_count=0.5)
