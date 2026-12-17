"""Perakitan StateGraph workflow rekomendasi (docs/03)."""

from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from app.graph.edges import (
    route_after_curation,
    route_after_retrieval,
    route_after_validation,
)
from app.graph.nodes.curation import curate_vendors
from app.graph.nodes.discovery import discover_external_vendors
from app.graph.nodes.enrichment import (
    enrich_stage_a,
    enrich_stage_b_shipping,
    validate_enrichment,
)
from app.graph.nodes.ranking import freeze_recommendations_node, rank_vendors
from app.graph.nodes.response import build_response
from app.graph.nodes.retrieval import normalize_candidates_node, retrieve_internal_vendors
from app.graph.nodes.synthesis import synthesize_response
from app.graph.nodes.validation import validate_request
from app.graph.state import ProcurementState

DEFAULT_RECURSION_LIMIT = 30


def build_graph(checkpointer: Optional[Any] = None) -> Any:
    """Rakit dan compile workflow lengkap dari validasi sampai build_response."""
    workflow = StateGraph(ProcurementState)

    workflow.add_node("validate_request", validate_request)
    workflow.add_node("retrieve_internal_vendors", retrieve_internal_vendors)
    workflow.add_node("normalize_candidates", normalize_candidates_node)
    workflow.add_node("curate_vendors", curate_vendors)
    workflow.add_node("discover_external_vendors", discover_external_vendors)
    workflow.add_node("rank_vendors", rank_vendors)
    workflow.add_node("freeze_recommendations", freeze_recommendations_node)
    workflow.add_node("enrich_stage_a", enrich_stage_a)
    workflow.add_node("enrich_stage_b_shipping", enrich_stage_b_shipping)
    workflow.add_node("validate_enrichment", validate_enrichment)
    workflow.add_node("synthesize_response", synthesize_response)
    workflow.add_node("build_response", build_response)

    workflow.add_edge(START, "validate_request")
    workflow.add_conditional_edges(
        "validate_request",
        route_after_validation,
        {
            "retrieve_internal_vendors": "retrieve_internal_vendors",
            "build_response": "build_response",
        },
    )
    workflow.add_conditional_edges(
        "retrieve_internal_vendors",
        route_after_retrieval,
        {
            "normalize_candidates": "normalize_candidates",
            "build_response": "build_response",
        },
    )
    workflow.add_edge("normalize_candidates", "curate_vendors")
    workflow.add_conditional_edges(
        "curate_vendors",
        route_after_curation,
        {
            "discover_external_vendors": "discover_external_vendors",
            "rank_vendors": "rank_vendors",
            "build_response": "build_response",
        },
    )
    # Loop fallback: kandidat eksternal dinormalisasi & dideduplikasi dulu,
    # lalu hanya pasangan (vendor_id, category) baru yang dikurasi ulang.
    workflow.add_edge("discover_external_vendors", "normalize_candidates")
    workflow.add_edge("rank_vendors", "freeze_recommendations")
    workflow.add_edge("freeze_recommendations", "enrich_stage_a")
    workflow.add_edge("enrich_stage_a", "enrich_stage_b_shipping")
    workflow.add_edge("enrich_stage_b_shipping", "validate_enrichment")
    workflow.add_edge("validate_enrichment", "synthesize_response")
    workflow.add_edge("synthesize_response", "build_response")
    workflow.add_edge("build_response", END)

    return workflow.compile(checkpointer=checkpointer)


def get_graph() -> Any:
    """Graph default tanpa checkpointer (dikompilasi ulang murah)."""
    return build_graph()
