"""Entry point pemanggilan workflow rekomendasi & AI discovery."""

from dataclasses import dataclass, field
import uuid
from typing import Any, Optional

from app.graph.builder import (
    DEFAULT_RECURSION_LIMIT,
    build_discovery_graph,
    build_graph,
)
from app.graph.deps import GraphDependencies, get_default_dependencies


@dataclass(frozen=True)
class RecommendationRunResult:
    """Respons final graph beserta trace eksekusi untuk log orchestrator."""

    response: dict[str, Any]
    execution_trace: list[dict[str, Any]] = field(default_factory=list)


async def _run_graph_with_trace(
    graph: Any,
    request_payload: dict[str, Any],
    *,
    request_id: Optional[str] = None,
    deps: Optional[GraphDependencies] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> RecommendationRunResult:
    """Jalankan graph terkompilasi dan kembalikan respons final + trace."""
    active_deps = deps or get_default_dependencies()
    initial_state: dict[str, Any] = {"request": request_payload}
    if request_id:
        initial_state["request_id"] = request_id
    else:
        initial_state["request_id"] = str(uuid.uuid4())

    final_state = await graph.ainvoke(
        initial_state,
        config={
            "configurable": {"deps": active_deps},
            "recursion_limit": recursion_limit,
        },
    )
    final_response = final_state.get("final_response")
    if not final_response:
        raise RuntimeError("Workflow selesai tanpa final_response")
    return RecommendationRunResult(
        response=final_response,
        execution_trace=list(final_state.get("execution_trace") or []),
    )


async def run_recommendation_with_trace(
    request_payload: dict[str, Any],
    *,
    request_id: Optional[str] = None,
    deps: Optional[GraphDependencies] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> RecommendationRunResult:
    """Jalankan flow utama (internal only) dan kembalikan respons + trace."""
    return await _run_graph_with_trace(
        build_graph(),
        request_payload,
        request_id=request_id,
        deps=deps,
        recursion_limit=recursion_limit,
    )


async def run_recommendation(
    request_payload: dict[str, Any],
    *,
    request_id: Optional[str] = None,
    deps: Optional[GraphDependencies] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    """Jalankan flow utama dan kembalikan ``RecommendationResponseSchema`` dict."""
    outcome = await run_recommendation_with_trace(
        request_payload,
        request_id=request_id,
        deps=deps,
        recursion_limit=recursion_limit,
    )
    return outcome.response


async def run_ai_discovery_with_trace(
    request_payload: dict[str, Any],
    *,
    request_id: Optional[str] = None,
    deps: Optional[GraphDependencies] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> RecommendationRunResult:
    """Jalankan flow AI discovery (Google Places) dan kembalikan respons + trace."""
    return await _run_graph_with_trace(
        build_discovery_graph(),
        request_payload,
        request_id=request_id,
        deps=deps,
        recursion_limit=recursion_limit,
    )


async def run_ai_discovery(
    request_payload: dict[str, Any],
    *,
    request_id: Optional[str] = None,
    deps: Optional[GraphDependencies] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    """Jalankan flow AI discovery dan kembalikan respons internal lengkap."""
    outcome = await run_ai_discovery_with_trace(
        request_payload,
        request_id=request_id,
        deps=deps,
        recursion_limit=recursion_limit,
    )
    return outcome.response
