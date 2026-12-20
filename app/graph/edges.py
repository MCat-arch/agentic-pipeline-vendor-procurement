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


def route_after_validation_discovery(
    state: ProcurementState,
) -> Literal["discover_external_vendors", "build_response"]:
    if _has_error(state, "validation_error"):
        return "build_response"
    return "discover_external_vendors"


def route_after_retrieval(
    state: ProcurementState,
) -> Literal["normalize_candidates", "build_response"]:
    if _has_error(state, "processing_error"):
        return "build_response"
    return "normalize_candidates"


def route_after_curation(
    state: ProcurementState,
) -> Literal["rank_vendors", "build_response"]:
    """Percabangan pasca-kurasi (docs/03 §4.1), tanpa fallback otomatis.

    1. ``processing_error`` -> ``build_response``.
    2. ``valid_count == 0`` -> ``build_response`` (no_recommendation).
    3. ``valid_count >= 1`` -> ``rank_vendors`` seadanya sesuai jumlah valid.
    """
    if _has_error(state, "processing_error"):
        return "build_response"

    valid_count = len(state.get("valid_vendors") or [])
    if valid_count == 0:
        return "build_response"
    return "rank_vendors"
