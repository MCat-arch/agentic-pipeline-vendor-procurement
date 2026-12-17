"""Node 2 & 3: retrieval internal (Atlas Vector Search) dan normalisasi kandidat."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.services.retrieval_service import RetrievalService, normalize_candidates


async def retrieve_internal_vendors(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Ambil kandidat internal via Vector Search lalu filter radius user."""
    deps = get_dependencies(config)
    request = state.get("request") or {}
    service = RetrievalService(deps.vendor_repository, deps.embedding_service)

    try:
        raw_candidates, metadata = await service.retrieve_internal(request)
    except Exception as exc:  # noqa: BLE001 - kegagalan kritis sebelum ranking
        error = error_entry(
            "retrieve_internal_vendors",
            "processing_error",
            f"Retrieval internal gagal: {type(exc).__name__}: {exc}",
        )
        return {
            "internal_candidates": [],
            "candidates": [],
            "retrieval_metadata": {"error": error["message"]},
            "errors": [*(state.get("errors") or []), error],
            "execution_trace": trace_entry(
                state, "retrieve_internal_vendors", "error", error=type(exc).__name__
            ),
        }

    return {
        "internal_candidates": raw_candidates,
        "external_candidates": list(state.get("external_candidates") or []),
        "retrieval_metadata": metadata,
        "execution_trace": trace_entry(
            state,
            "retrieve_internal_vendors",
            "ok",
            mode=metadata.get("retrieval_mode"),
            raw_count=metadata.get("raw_count", 0),
            within_radius=metadata.get("within_radius_count", 0),
        ),
    }


async def normalize_candidates_node(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Samakan semua kandidat ke ``VendorSchema`` dan deduplikasi.

    Kandidat internal diproses lebih dulu sehingga bila vendor yang sama muncul
    di MongoDB dan Google Places hanya satu identitas yang tersisa.
    """
    raw_candidates = [
        *(state.get("internal_candidates") or []),
        *(state.get("external_candidates") or []),
    ]
    unique, metadata = normalize_candidates(raw_candidates)

    retrieval_metadata = dict(state.get("retrieval_metadata") or {})
    retrieval_metadata["normalization"] = metadata
    errors = list(state.get("errors") or [])
    if metadata["invalid_count"]:
        errors.append(
            error_entry(
                "normalize_candidates",
                "invalid_candidate",
                f"{metadata['invalid_count']} kandidat tidak sesuai VendorSchema dilewati",
            )
        )

    return {
        "candidates": unique,
        "retrieval_metadata": retrieval_metadata,
        "errors": errors,
        "execution_trace": trace_entry(
            state,
            "normalize_candidates",
            "ok",
            normalized=metadata["normalized_count"],
            duplicates=metadata["duplicate_count"],
            invalid=metadata["invalid_count"],
        ),
    }
