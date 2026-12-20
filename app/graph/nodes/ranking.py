"""Node 6 & 7: ranking Model 2 pada vendor VALID dan ranking freeze (top <= 3)."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.request import RankingWeights
from app.services.ranking_service import (
    MAX_TOP_K,
    freeze_recommendations,
)
from app.services.retrieval_service import build_retrieval_query_text


async def rank_vendors(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Jalankan Model 2 hanya pada ``valid_vendors`` dengan bobot user."""
    deps = get_dependencies(config)
    request = state.get("request") or {}
    valid_vendors = list(state.get("valid_vendors") or [])
    base_metadata: dict[str, Any] = {
        "model_version": None,
        "weights": request.get("weights"),
        "max_distance_km": request.get("max_distance_km"),
        "input_count": len(valid_vendors),
        "ranked_count": 0,
        "requested_top_k": int(request.get("top_k", MAX_TOP_K)),
    }

    if not valid_vendors:
        return {
            "ranked_vendors": [],
            "ranking_metadata": base_metadata,
            "execution_trace": trace_entry(state, "rank_vendors", "skipped", reason="NO_VALID"),
        }

    user_location = request.get("user_location") or {}
    try:
        weights = RankingWeights.model_validate(request.get("weights") or {})
        ranked = deps.ranking_service.rank(
            valid_vendors,
            weights=weights,
            max_distance_km=float(request.get("max_distance_km", 25.0)),
            user_location=user_location,
            top_k=MAX_TOP_K,
            query_text=build_retrieval_query_text(request),
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "ranked_vendors": [],
            "ranking_metadata": {
                **base_metadata,
                "error": f"{type(exc).__name__}: {exc}",
            },
            "errors": [
                *(state.get("errors") or []),
                error_entry(
                    "rank_vendors",
                    "processing_error",
                    f"Ranking Model 2 gagal: {type(exc).__name__}: {exc}",
                ),
            ],
            "execution_trace": trace_entry(state, "rank_vendors", "error"),
        }

    vendors_by_id = {str(v["id"]): v for v in valid_vendors}
    rows: list[dict[str, Any]] = []
    for row in ranked:
        vendor = dict(vendors_by_id.get(row.vendor_id, {}))
        # Jarak yang dipakai ranking (dari koordinat user) harus menjadi jarak
        # yang ditampilkan pada penjelasan dan respons publik. Tanpa ini,
        # vendor Google Places tetap berjarak None dan vendor internal memakai
        # kolom ``jarak`` statis dari dataset.
        if row.distance_km is not None:
            vendor["distance_km"] = row.distance_km
            vendor["jarak"] = row.distance_km
        rows.append(
            {
                **row.as_dict(),
                "vendor": vendor,
                "curation_status": vendor.get("curation_status", "VALID"),
            }
        )

    metadata = {
        **base_metadata,
        "model_version": deps.ranking_service.model_version,
        "ranked_count": len(rows),
    }
    return {
        "ranked_vendors": rows,
        "ranking_metadata": metadata,
        "execution_trace": trace_entry(
            state, "rank_vendors", "ok", ranked_count=len(rows)
        ),
    }


async def freeze_recommendations_node(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Potong ke ``request.top_k`` (<=3) dan kunci ``rank`` + ``ranking_score``."""
    request = state.get("request") or {}
    ranked = list(state.get("ranked_vendors") or [])
    top_k = int(request.get("top_k", MAX_TOP_K))
    try:
        frozen = freeze_recommendations(ranked, top_k=top_k)
    except ValueError as exc:
        return {
            "selected_vendors": [],
            "ranking_metadata": {
                **dict(state.get("ranking_metadata") or {}),
                "error": str(exc),
            },
            "errors": [
                *(state.get("errors") or []),
                error_entry("freeze_recommendations", "processing_error", str(exc)),
            ],
            "execution_trace": trace_entry(state, "freeze_recommendations", "error"),
        }

    by_id = {str(row["vendor_id"]): row for row in ranked}
    selected = [
        {**by_id[item["vendor_id"]], **item}
        for item in frozen
        if item["vendor_id"] in by_id
    ]
    metadata = {
        **dict(state.get("ranking_metadata") or {}),
        "selected_count": len(selected),
        "top_k": top_k,
        "frozen": True,
        "frozen_signature": [
            [item["vendor_id"], item["rank"], item["ranking_score"]] for item in selected
        ],
    }
    return {
        "selected_vendors": selected,
        "ranking_metadata": metadata,
        "execution_trace": trace_entry(
            state, "freeze_recommendations", "ok", selected_count=len(selected)
        ),
    }
