"""Helper kecil untuk trace & error lintas node LangGraph."""

from datetime import datetime, timezone
from typing import Any, Mapping


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def trace_entry(
    state: Mapping[str, Any], node: str, trace_status: str = "ok", **details: Any
) -> list[dict[str, Any]]:
    """Kembalikan daftar trace lama + satu entri baru (state tanpa reducer)."""
    entry = {
        "node": node,
        "status": trace_status,
        "timestamp": _now_iso(),
    }
    if details:
        entry["details"] = details
    return [*(state.get("execution_trace") or []), entry]


def error_entry(
    node: str, error_type: str, message: str, **extra: Any
) -> dict[str, Any]:
    entry = {
        "node": node,
        "type": error_type,
        "message": message,
        "timestamp": _now_iso(),
    }
    entry.update(extra)
    return entry


def append_errors(
    state: Mapping[str, Any], *entries: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [*(state.get("errors") or []), *[dict(e) for e in entries]]
