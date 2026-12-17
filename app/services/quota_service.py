"""Pencatatan metrik panggilan API eksternal (docs/04 §4.2).

Modul ini sengaja tidak menambah koleksi MongoDB baru: metrik disimpan sebagai
event terstruktur di memori proses (bounded) dan dapat dibaca untuk observability
serta test. Idempotensi shipping tetap dijaga oleh koleksi ``shipping_quotes``.
"""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional

VALID_QUOTA_STATUSES = {"success", "failed", "timeout", "retry"}
DEFAULT_MAX_EVENTS = 1000


class QuotaService:
    """Menyimpan metrik terbaru panggilan Places, Web Search/Fetch, LLM, Shipping."""

    def __init__(self, max_events: int = DEFAULT_MAX_EVENTS) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_events)))
        self._lock = Lock()

    def record(
        self,
        *,
        provider: str,
        status: str,
        vendor_id: Optional[str] = None,
        request_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if status not in VALID_QUOTA_STATUSES:
            raise ValueError(f"Status quota tidak valid: {status!r}")
        if not provider:
            raise ValueError("provider wajib diisi")
        ts = timestamp or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        event = {
            "provider": str(provider),
            "vendor_id": vendor_id,
            "request_id": request_id,
            "status": status,
            "timestamp": ts.astimezone(timezone.utc),
        }
        if metadata:
            event["metadata"] = dict(metadata)
        with self._lock:
            self._events.append(event)
        return dict(event)

    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._events]

    def events_for_request(self, request_id: str) -> list[dict[str, Any]]:
        return [item for item in self.events() if item.get("request_id") == request_id]

    def events_for_vendor(self, vendor_id: str) -> list[dict[str, Any]]:
        return [item for item in self.events() if item.get("vendor_id") == vendor_id]

    def snapshot(self) -> dict[str, Any]:
        """Ringkasan jumlah panggilan per provider dan status."""
        events = self.events()
        per_provider: dict[str, Counter[str]] = {}
        for event in events:
            per_provider.setdefault(event["provider"], Counter())[event["status"]] += 1
        return {
            "total_events": len(events),
            "by_provider": {
                provider: dict(counter) for provider, counter in per_provider.items()
            },
        }

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


_QUOTA_SINGLETON = QuotaService()


def get_quota_service() -> QuotaService:
    """Singleton quota service untuk aplikasi."""
    return _QUOTA_SINGLETON
