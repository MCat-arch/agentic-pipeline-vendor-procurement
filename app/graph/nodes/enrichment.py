"""Node 8-10: staged parallel enrichment, validasi Pydantic & ranking invariant.

Stage A menjalankan Business + Product enrichment paralel per vendor di bawah
semaphore & timeout per task. Stage B menjalankan Shipping setelah Stage A
selesai. Bila provider belum dikonfigurasi, node mengisi status
``unavailable``/``skipped`` secara eksplisit (tidak mengarang data).
"""

import asyncio
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from app.graph.deps import GraphDependencies, get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.product import ProductExtractionSchema
from app.schemas.response import RecommendationExplanation
from app.schemas.shipping import ShippingResponseSchema
from app.services.ranking_service import validate_ranking_invariant
from app.utils.concurrency import run_bounded_task

BUSINESS_TIMEOUT_SEC = 8.0
PRODUCT_TIMEOUT_SEC = 12.0
SHIPPING_TIMEOUT_SEC = 8.0

PRODUCT_REQUIRED_FIELDS = ["unit_price", "weight_per_unit_gram"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _unavailable_business(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "error_reason": reason}


def _unavailable_product(reason: str) -> dict[str, Any]:
    return {
        "match_status": "not_found",
        "unit_price": None,
        "weight_per_unit_gram": None,
        "missing_fields": [*PRODUCT_REQUIRED_FIELDS, "product_enrichment_unavailable"],
        "provenance": {
            "source_type": "enrichment_unavailable",
            "retrieved_at": _now().isoformat(),
            "confidence": 0.0,
            "evidence_snippet": None,
        },
        "error_reason": reason,
    }


async def _call_provider(provider: Any, **kwargs: Any) -> dict[str, Any]:
    """Bungkus pemanggilan provider agar error sinkron pun tertangkap timeout."""
    return await provider(**kwargs)


async def enrich_stage_a(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Business + Product enrichment paralel untuk maksimal 3 vendor terpilih."""
    deps: GraphDependencies = get_dependencies(config)
    selected = list(state.get("selected_vendors") or [])
    # Salinan request + request_id internal untuk metrik kuota; state asli tidak diubah.
    request = {
        **dict(state.get("request") or {}),
        "_request_id": state.get("request_id"),
    }
    semaphore = asyncio.Semaphore(max(1, int(deps.settings.enrichment_concurrency_limit)))

    business_results: dict[str, dict[str, Any]] = {}
    product_results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, str, asyncio.Task[dict[str, Any]] | Any]] = []

    for row in selected:
        vendor_id = str(row["vendor_id"])
        vendor = dict(row.get("vendor") or {})

        if deps.business_enrichment is None:
            business_results[vendor_id] = _unavailable_business(
                "BUSINESS_ENRICHMENT_NOT_CONFIGURED"
            )
        else:
            coro = _call_provider(
                deps.business_enrichment, vendor=vendor, request=request
            )
            pending.append(
                (
                    "business",
                    vendor_id,
                    run_bounded_task(
                        semaphore, coro, BUSINESS_TIMEOUT_SEC, f"business:{vendor_id}"
                    ),
                )
            )

        if deps.product_enrichment is None:
            product_results[vendor_id] = _unavailable_product(
                "PRODUCT_ENRICHMENT_NOT_CONFIGURED"
            )
        else:
            coro = _call_provider(
                deps.product_enrichment, vendor=vendor, request=request
            )
            pending.append(
                (
                    "product",
                    vendor_id,
                    run_bounded_task(
                        semaphore, coro, PRODUCT_TIMEOUT_SEC, f"product:{vendor_id}"
                    ),
                )
            )

    if pending:
        outcomes = await asyncio.gather(*(item[2] for item in pending))
        for (kind, vendor_id, _), outcome in zip(pending, outcomes):
            if kind == "business":
                result = dict(outcome)
                if "task" in result and "error_reason" not in result:
                    result["error_reason"] = result.get("reason")
                business_results[vendor_id] = result
            else:
                result = dict(outcome)
                if "task" in result and "match_status" not in result:
                    result = _unavailable_product(str(result.get("reason") or "FAILED"))
                product_results[vendor_id] = result

    metadata = {
        "stage_a": {
            "vendor_count": len(selected),
            "tasks_launched": len(pending),
            "business_statuses": {
                vid: res.get("status") for vid, res in business_results.items()
            },
            "product_statuses": {
                vid: res.get("match_status") for vid, res in product_results.items()
            },
        }
    }
    return {
        "business_enrichment_results": business_results,
        "product_enrichment_results": product_results,
        "enrichment_metadata": metadata,
        "execution_trace": trace_entry(
            state,
            "enrich_stage_a",
            "ok",
            vendor_count=len(selected),
            tasks_launched=len(pending),
        ),
    }


async def enrich_stage_b_shipping(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Shipping enrichment per vendor; kegagalan satu vendor terisolasi."""
    deps: GraphDependencies = get_dependencies(config)
    selected = list(state.get("selected_vendors") or [])
    request = {
        **dict(state.get("request") or {}),
        "_request_id": state.get("request_id"),
    }
    shipping_pref = request.get("shipping") or {}
    enabled = bool(shipping_pref.get("enabled", True))
    business_results = state.get("business_enrichment_results") or {}
    product_results = state.get("product_enrichment_results") or {}
    provider_name = deps.settings.shipping_provider
    semaphore = asyncio.Semaphore(max(1, int(deps.settings.enrichment_concurrency_limit)))

    shipping_results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, Any]] = []

    for row in selected:
        vendor_id = str(row["vendor_id"])
        if not enabled:
            shipping_results[vendor_id] = {
                "status": "not_requested",
                "reason": "SHIPPING_NOT_REQUESTED",
                "provider": provider_name,
            }
            continue
        if deps.shipping_enrichment is None:
            shipping_results[vendor_id] = {
                "status": "skipped",
                "reason": "PROVIDER_NOT_CONFIGURED",
                "provider": provider_name,
            }
            continue
        coro = _call_provider(
            deps.shipping_enrichment,
            vendor=row,
            request=request,
            business=business_results.get(vendor_id),
            product=product_results.get(vendor_id),
        )
        pending.append(
            (
                vendor_id,
                run_bounded_task(
                    semaphore, coro, SHIPPING_TIMEOUT_SEC, f"shipping:{vendor_id}"
                ),
            )
        )

    if pending:
        outcomes = await asyncio.gather(*(item[1] for item in pending))
        for (vendor_id, _), outcome in zip(pending, outcomes):
            result = dict(outcome)
            if "task" in result and "reason" in result and "status" in result:
                result["status"] = (
                    "unavailable" if result.get("reason") == "TIMEOUT" else "failed"
                )
            shipping_results[vendor_id] = result

    previous_metadata = dict(state.get("enrichment_metadata") or {})
    metadata = {
        **previous_metadata,
        "stage_b": {
            "vendor_count": len(selected),
            "tasks_launched": len(pending),
            "shipping_enabled": enabled,
            "shipping_statuses": {
                vid: res.get("status") for vid, res in shipping_results.items()
            },
        },
    }
    return {
        "shipping_results": shipping_results,
        "enrichment_metadata": metadata,
        "execution_trace": trace_entry(
            state,
            "enrich_stage_b_shipping",
            "ok",
            vendor_count=len(selected),
            tasks_launched=len(pending),
        ),
    }


async def validate_enrichment(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Validasi Pydantic semua hasil enrichment + cek ranking invariant."""
    selected = list(state.get("selected_vendors") or [])
    request = state.get("request") or {}
    shipping_pref = request.get("shipping") or {}
    shipping_enabled = bool(shipping_pref.get("enabled", True))
    errors = list(state.get("errors") or [])

    raw_business = state.get("business_enrichment_results") or {}
    raw_product = state.get("product_enrichment_results") or {}
    raw_shipping = state.get("shipping_results") or {}

    business_results: dict[str, dict[str, Any]] = {}
    product_results: dict[str, dict[str, Any]] = {}
    shipping_results: dict[str, dict[str, Any]] = {}
    enriched_rows: list[dict[str, Any]] = []

    for row in selected:
        vendor_id = str(row["vendor_id"])

        try:
            business = BusinessEnrichmentSchema.model_validate(
                raw_business.get(vendor_id)
                or _unavailable_business("BUSINESS_ENRICHMENT_NOT_RUN")
            ).model_dump(mode="json")
        except ValidationError as exc:
            business = BusinessEnrichmentSchema.model_validate(
                {"status": "failed", "error_reason": f"INVALID_BUSINESS_DATA: {exc.error_count()} error"}
            ).model_dump(mode="json")
            errors.append(
                error_entry(
                    "validate_enrichment",
                    "invalid_enrichment",
                    f"Business enrichment {vendor_id} tidak valid",
                )
            )

        try:
            product = ProductExtractionSchema.model_validate(
                raw_product.get(vendor_id)
                or _unavailable_product("PRODUCT_ENRICHMENT_NOT_RUN")
            ).model_dump(mode="json")
        except ValidationError:
            product = ProductExtractionSchema.model_validate(
                _unavailable_product("INVALID_PRODUCT_DATA")
            ).model_dump(mode="json")
            product.pop("error_reason", None)
            errors.append(
                error_entry(
                    "validate_enrichment",
                    "invalid_enrichment",
                    f"Product enrichment {vendor_id} tidak valid",
                )
            )

        shipping_raw = raw_shipping.get(vendor_id)
        if shipping_raw is None:
            shipping_raw = {
                "status": "skipped",
                "reason": "SHIPPING_NOT_RUN",
                "provider": None,
            }
        try:
            shipping = ShippingResponseSchema.model_validate(shipping_raw).model_dump(
                mode="json"
            )
        except ValidationError:
            shipping = {
                "status": "failed",
                "reason": "INVALID_SHIPPING_DATA",
                "rates": [],
            }
            errors.append(
                error_entry(
                    "validate_enrichment",
                    "invalid_enrichment",
                    f"Shipping enrichment {vendor_id} tidak valid",
                )
            )

        business_results[vendor_id] = business
        product_results[vendor_id] = product
        shipping_results[vendor_id] = shipping
        enriched_rows.append(
            {
                "vendor_id": row["vendor_id"],
                "rank": row["rank"],
                "ranking_score": row["ranking_score"],
                "business_enrichment": business,
                "product_enrichment": product,
                "shipping": shipping,
            }
        )

    # Invariant keras: urutan, rank, dan skor tidak boleh berubah setelah freeze.
    validate_ranking_invariant(selected, enriched_rows)

    business_ok = all(
        res.get("status") == "success" for res in business_results.values()
    )
    product_ok = all(
        res.get("match_status") in {"matched", "partially_matched"}
        for res in product_results.values()
    )
    shipping_ok = (not shipping_enabled) or all(
        res.get("status") in {"available", "not_requested"}
        for res in shipping_results.values()
    )
    all_tasks_success = bool(selected) and business_ok and product_ok and shipping_ok

    previous_metadata = dict(state.get("enrichment_metadata") or {})
    metadata = {
        **previous_metadata,
        "validated": True,
        "invariant_passed": True,
        "all_tasks_success": all_tasks_success,
        "business_statuses": {
            vid: res.get("status") for vid, res in business_results.items()
        },
        "product_statuses": {
            vid: res.get("match_status") for vid, res in product_results.items()
        },
        "shipping_statuses": {
            vid: res.get("status") for vid, res in shipping_results.items()
        },
    }
    return {
        "business_enrichment_results": business_results,
        "product_enrichment_results": product_results,
        "shipping_results": shipping_results,
        "enrichment_metadata": metadata,
        "errors": errors,
        "execution_trace": trace_entry(
            state,
            "validate_enrichment",
            "ok",
            invariant_passed=True,
            all_tasks_success=all_tasks_success,
        ),
    }
