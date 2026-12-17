"""Node 1: validasi request & inisialisasi trace."""

import uuid
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.request import UserRequestSchema


async def validate_request(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Validasi ``UserRequestSchema``; request_id dibuat bila belum ada."""
    request_id = state.get("request_id") or str(uuid.uuid4())
    raw_request = state.get("request") or {}

    try:
        parsed = UserRequestSchema.model_validate(raw_request)
    except ValidationError as exc:
        errors = [
            error_entry(
                "validate_request",
                "validation_error",
                "Payload request tidak valid",
                details=exc.errors(include_url=False, include_context=False),
            )
        ]
        return {
            "request_id": request_id,
            "request": dict(raw_request) if isinstance(raw_request, dict) else {},
            "errors": errors,
            "execution_trace": trace_entry(
                state, "validate_request", "error", error_count=len(exc.errors())
            ),
        }

    request_data = parsed.model_dump(mode="json")
    # Pastikan top_k maksimal 3 (sudah divalidasi schema, dicek ulang di sini
    # agar kontrak ranking tetap aman bila schema berubah).
    if not 1 <= int(request_data["top_k"]) <= 3:
        errors = [
            error_entry(
                "validate_request",
                "validation_error",
                "top_k harus 1..3",
            )
        ]
        return {
            "request_id": request_id,
            "request": request_data,
            "errors": errors,
            "execution_trace": trace_entry(state, "validate_request", "error"),
        }

    # Sentuh dependency agar konfigurasi yang rusak ketahuan lebih awal.
    _ = get_dependencies(config)
    return {
        "request_id": request_id,
        "request": request_data,
        "errors": list(state.get("errors") or []),
        "fallback_executed": False,
        "execution_trace": trace_entry(
            state, "validate_request", "ok", top_k=request_data["top_k"]
        ),
    }
