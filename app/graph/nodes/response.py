"""Node 12: susun ``RecommendationResponseSchema`` final & simpan log."""

from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.enums import ApiResponseStatus
from app.schemas.response import (
    RankedVendorOutput,
    RecommendationExplanation,
    RecommendationResponseSchema,
)
from app.schemas.vendor import VendorSchema
from app.schemas.enrichment import BusinessEnrichmentSchema
from app.schemas.product import ProductExtractionSchema
from app.schemas.shipping import ShippingResponseSchema


def _determine_status(state: ProcurementState) -> ApiResponseStatus:
    errors = state.get("errors") or []
    error_types = {str(e.get("type")) for e in errors}
    if "validation_error" in error_types:
        return ApiResponseStatus.VALIDATION_ERROR
    if "processing_error" in error_types:
        return ApiResponseStatus.PROCESSING_ERROR

    selected = state.get("selected_vendors") or []
    if not selected:
        return ApiResponseStatus.NO_RECOMMENDATION

    enrichment_metadata = state.get("enrichment_metadata") or {}
    synthesis_metadata = state.get("synthesis_metadata") or {}
    all_enrichment_ok = bool(enrichment_metadata.get("all_tasks_success"))
    synthesis_ok = synthesis_metadata.get("source") == "llm"
    if all_enrichment_ok and synthesis_ok:
        return ApiResponseStatus.SUCCESS
    return ApiResponseStatus.PARTIAL_SUCCESS


def _build_recommendations(
    state: ProcurementState,
) -> list[RankedVendorOutput]:
    selected = state.get("selected_vendors") or []
    business = state.get("business_enrichment_results") or {}
    product = state.get("product_enrichment_results") or {}
    shipping = state.get("shipping_results") or {}
    now_iso = datetime.now(timezone.utc).isoformat()

    outputs: list[RankedVendorOutput] = []
    for row in selected:
        vendor_id = str(row["vendor_id"])
        business_payload = business.get(vendor_id) or {
            "status": "unavailable",
            "error_reason": "BUSINESS_ENRICHMENT_NOT_AVAILABLE",
        }
        product_payload = product.get(vendor_id) or {
            "match_status": "not_found",
            "missing_fields": ["product_enrichment_unavailable"],
        }
        shipping_payload = shipping.get(vendor_id) or {
            "status": "unavailable",
            "reason": "SHIPPING_NOT_AVAILABLE",
        }
        outputs.append(
            RankedVendorOutput(
                vendor_id=vendor_id,
                rank=int(row["rank"]),
                ranking_score=float(row["ranking_score"]),
                curation_status="VALID",
                vendor=VendorSchema.model_validate(row["vendor"]),
                business_enrichment=BusinessEnrichmentSchema.model_validate(
                    business_payload
                ),
                product_enrichment=ProductExtractionSchema.model_validate(product_payload),
                shipping=ShippingResponseSchema.model_validate(shipping_payload),
            )
        )
    return outputs


async def build_response(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Bangun respons akhir; array rekomendasi selalu dari state Python."""
    deps = get_dependencies(config)
    request_id = str(state.get("request_id") or "")
    errors = list(state.get("errors") or [])
    status = _determine_status(state)
    selected = state.get("selected_vendors") or []

    recommendations: list[RankedVendorOutput] = []
    explanation: RecommendationExplanation | None = None
    if status in {ApiResponseStatus.SUCCESS, ApiResponseStatus.PARTIAL_SUCCESS}:
        recommendations = _build_recommendations(state)
        explanation_payload = state.get("explanation") or {}
        if explanation_payload:
            explanation = RecommendationExplanation.model_validate(explanation_payload)

    metadata: dict[str, Any] = {
        "fallback_executed": bool(state.get("fallback_executed", False)),
        "retrieval": state.get("retrieval_metadata") or {},
        "curation": state.get("curation_metadata") or {},
        "ranking": state.get("ranking_metadata") or {},
        "enrichment": state.get("enrichment_metadata") or {},
        "synthesis": state.get("synthesis_metadata") or {},
        "error_count": len(errors),
        "errors": errors,
    }

    response = RecommendationResponseSchema(
        request_id=request_id,
        status=status,
        recommendations=recommendations,
        explanation=explanation,
        metadata=metadata,
        created_at=datetime.now(timezone.utc),
    )
    response_dict = response.model_dump(mode="json")

    log_status = (
        "failed"
        if status
        in {ApiResponseStatus.PROCESSING_ERROR, ApiResponseStatus.VALIDATION_ERROR}
        else "completed"
    )
    try:
        await deps.log_repository.update_result(
            request_id=request_id,
            status=log_status,
            response=response_dict,
            errors=errors,
            execution_trace=list(state.get("execution_trace") or []),
        )
    except Exception as exc:  # noqa: BLE001 - respons tetap dikembalikan
        log_error = error_entry(
            "build_response",
            "log_persistence_failed",
            f"Gagal menyimpan recommendation_logs: {type(exc).__name__}: {exc}",
        )
        errors.append(log_error)
        response.metadata["log_persistence_error"] = log_error["message"]
        response.metadata["error_count"] = len(errors)
        response.metadata["errors"] = errors
        response_dict = response.model_dump(mode="json")

    return {
        "final_response": response_dict,
        "errors": errors,
        "execution_trace": trace_entry(
            state,
            "build_response",
            "ok",
            status=status.value,
            recommendation_count=len(recommendations),
            selected_count=len(selected),
        ),
    }
