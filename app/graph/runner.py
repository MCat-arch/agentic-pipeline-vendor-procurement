"""Entry point pemanggilan workflow rekomendasi."""

import uuid
from typing import Any, Optional

from app.graph.builder import DEFAULT_RECURSION_LIMIT, build_graph
from app.graph.deps import GraphDependencies, get_default_dependencies


async def run_recommendation(
    request_payload: dict[str, Any],
    *,
    request_id: Optional[str] = None,
    deps: Optional[GraphDependencies] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    """Jalankan graph lengkap dan kembalikan ``RecommendationResponseSchema`` dict.

    Dependency bisa di-inject untuk test atau untuk mengganti provider eksternal.
    """
    active_deps = deps or get_default_dependencies()
    graph = build_graph()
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
    return final_response
