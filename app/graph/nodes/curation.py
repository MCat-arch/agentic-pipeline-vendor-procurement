"""Node 4: kurasi vendor dengan Model 1 (deterministik, Joblib ML)."""

from collections import Counter
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.enums import CurationStatus
from app.services.curation_service import (
    DEFAULT_MAX_RADIUS_KM,
    curation_feature_from_vendor,
)


def _curation_key(vendor_id: str, category: str) -> str:
    return f"{vendor_id}::{category}"


async def curate_vendors(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Jalankan Model 1 hanya untuk pasangan ``(vendor_id, category)`` baru.

    Hasil yang sudah ada di ``curated_vendors`` dipakai ulang (cache dalam
    state), sehingga loop fallback eksternal tidak mengevaluasi ulang vendor
    internal. ``INVALID`` dan ``UNCERTAIN`` tidak pernah masuk ``valid_vendors``.
    """
    deps = get_dependencies(config)
    request = state.get("request") or {}
    category = str((request.get("product") or {}).get("category") or "")
    user_location = request.get("user_location") or {}
    max_radius_km = float(request.get("max_distance_km") or DEFAULT_MAX_RADIUS_KM)
    candidates = list(state.get("candidates") or [])

    records_by_key: dict[str, dict[str, Any]] = {}
    for record in state.get("curated_vendors") or []:
        key = _curation_key(str(record["vendor_id"]), str(record["category"]))
        records_by_key[key] = dict(record)

    evaluated_now = 0
    cache_hits = 0
    persistence_errors: list[dict[str, str]] = []
    errors = list(state.get("errors") or [])

    for vendor in candidates:
        vendor_id = str(vendor.get("id") or "")
        if not vendor_id:
            continue
        key = _curation_key(vendor_id, category)
        record = records_by_key.get(key)
        if record is not None:
            cache_hits += 1
            continue

        try:
            result = deps.curation_service.evaluate(
                vendor_id=vendor_id,
                category=category,
                features=curation_feature_from_vendor(
                    vendor, category, user_location=user_location
                ),
                max_radius_km=max_radius_km,
            )
        except Exception as exc:  # noqa: BLE001 - kegagalan model = error kritis
            errors.append(
                error_entry(
                    "curate_vendors",
                    "processing_error",
                    f"Model 1 gagal mengevaluasi {vendor_id}: {type(exc).__name__}: {exc}",
                )
            )
            return {
                "valid_vendors": [],
                "curated_vendors": list(records_by_key.values()),
                "curation_metadata": {
                    "category": category,
                    "total_candidates": len(candidates),
                    "evaluated_now": evaluated_now,
                    "cache_hits": cache_hits,
                    "valid_count": 0,
                    "max_radius_km": max_radius_km,
                    "error": True,
                },
                "errors": errors,
                "execution_trace": trace_entry(
                    state, "curate_vendors", "error", vendor_id=vendor_id
                ),
            }

        record = result.model_dump(mode="json")
        records_by_key[key] = record
        evaluated_now += 1

        # Audit trail ke vendor_curation; kegagalan simpan tidak membatalkan
        # rekomendasi karena hasil tetap tersedia di state.
        try:
            await deps.curation_repository.upsert_evaluation(
                vendor_id=vendor_id,
                category=category,
                status=result.status,
                confidence=result.confidence,
                keakuratan=result.keakuratan,
                alasan_evaluasi=result.alasan_evaluasi,
                matched_keyword=result.matched_keyword,
                model_version=result.model_version,
                evaluated_at=result.evaluated_at,
            )
        except Exception as exc:  # noqa: BLE001
            persistence_errors.append(
                {"vendor_id": vendor_id, "reason": f"{type(exc).__name__}: {exc}"}
            )

    status_counts = Counter(str(r.get("status")) for r in records_by_key.values())
    valid_vendors: list[dict[str, Any]] = []
    for candidate in candidates:
        vendor_id = str(candidate.get("id") or "")
        record = records_by_key.get(_curation_key(vendor_id, category))
        if record and record.get("status") == CurationStatus.VALID.value:
            valid_vendors.append(
                {
                    **candidate,
                    "curation_status": CurationStatus.VALID.value,
                    "curation_confidence": record.get("confidence"),
                    "curation_keakuratan": record.get("keakuratan"),
                    "curation_alasan_evaluasi": record.get("alasan_evaluasi"),
                    "curation_matched_keyword": record.get("matched_keyword"),
                    "curation_model_version": record.get("model_version"),
                }
            )

    metadata = {
        "category": category,
        "total_candidates": len(candidates),
        "evaluated_now": evaluated_now,
        "cache_hits": cache_hits,
        "status_counts": dict(status_counts),
        "valid_count": len(valid_vendors),
        "max_radius_km": max_radius_km,
        "model_version": deps.curation_service.model_version,
        "persistence_errors": persistence_errors,
    }
    return {
        "curated_vendors": list(records_by_key.values()),
        "valid_vendors": valid_vendors,
        "curation_metadata": metadata,
        "errors": errors,
        "execution_trace": trace_entry(
            state,
            "curate_vendors",
            "ok",
            evaluated_now=evaluated_now,
            cache_hits=cache_hits,
            valid_count=len(valid_vendors),
        ),
    }
