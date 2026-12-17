"""Conditional edges LangGraph (docs/03 §4)."""

from typing import Any, Literal, Mapping

from app.graph.state import ProcurementState


def _has_error(state: Mapping[str, Any], error_type: str) -> bool:
    return any(
        isinstance(error, Mapping) and error.get("type") == error_type
        for error in (state.get("errors") or [])
    )


def route_after_validation(
    state: ProcurementState,
) -> Literal["retrieve_internal_vendors", "build_response"]:
    if _has_error(state, "validation_error"):
        return "build_response"
    return "retrieve_internal_vendors"


def route_after_retrieval(
    state: ProcurementState,
) -> Literal["normalize_candidates", "build_response"]:
    if _has_error(state, "processing_error"):
        return "build_response"
    return "normalize_candidates"


def route_after_curation(
    state: ProcurementState,
) -> Literal["discover_external_vendors", "rank_vendors", "build_response"]:
    """Percabangan pasca-kurasi (post-curation sufficiency, docs/03 §4.1).

    1. Valid count < target dan fallback belum jalan -> discovery eksternal.
    2. Valid count == 0 (fallback sudah jalan) -> no_recommendation.
    3. Valid count >= 1 -> ranking (walau kurang dari target).
    """
    if _has_error(state, "processing_error"):
        return "build_response"

    request = state.get("request") or {}
    target = int(request.get("top_k", 3))
    valid_count = len(state.get("valid_vendors") or [])
    fallback_executed = bool(state.get("fallback_executed", False))

    if valid_count < target and not fallback_executed:
        return "discover_external_vendors"
    if valid_count == 0:
        return "build_response"
    return "rank_vendors"
