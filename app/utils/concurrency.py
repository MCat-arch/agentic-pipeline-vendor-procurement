"""Utilitas eksekusi task async dengan semaphore & timeout (docs/04 §2)."""

import asyncio
from typing import Any, Awaitable


async def run_bounded_task(
    semaphore: asyncio.Semaphore,
    coro: Awaitable[dict[str, Any]],
    timeout_sec: float,
    task_name: str,
) -> dict[str, Any]:
    """Jalankan satu task di bawah semaphore; error/timeout menjadi status data.

    Task yang gagal tidak pernah melempar ke pemanggil sehingga task lain tetap
    selesai. Bentuk hasil error: ``{"status", "task", "reason"}``.
    """
    async with semaphore:
        try:
            return await asyncio.wait_for(coro, timeout=timeout_sec)
        except asyncio.TimeoutError:
            return {
                "status": "unavailable",
                "task": task_name,
                "reason": "TIMEOUT",
            }
        except Exception as exc:  # noqa: BLE001 - isolasi kegagalan per task
            return {
                "status": "failed",
                "task": task_name,
                "reason": type(exc).__name__,
            }
