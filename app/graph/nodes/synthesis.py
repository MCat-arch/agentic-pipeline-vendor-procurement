"""Node 11: penyusunan explanation (LLM opsional + fallback deterministik).

Node ini hanya menyusun teks penjelasan dari data yang sudah dibekukan dan
tervalidasi. Ia tidak pernah mengubah urutan, rank, skor, atau daftar vendor.
Bila provider LLM belum dikonfigurasi/gagal, fallback deterministik dipakai
dan status akhir menjadi ``partial_success``.
"""

import copy
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.response import RecommendationExplanation


def _format_km(distance_km: Any) -> str:
    if distance_km is None:
        return "-"
    return f"{float(distance_km):.1f} km"


def _build_fallback_explanation(
    payload: dict[str, Any], reason: str | None = None
) -> dict[str, Any]:
    """Penjelasan deterministik dari data tervalidasi, tanpa klaim baru."""
    language = payload.get("request", {}).get("language", "id")
    recommendations = payload.get("recommendations") or []
    count = len(recommendations)

    if language == "en":
        summary = (
            f"{count} vendors are recommended in the fixed deterministic ranking order."
            if count
            else "No vendor matched the request."
        )
        vendor_explanations = []
        limitations = []
        for item in recommendations:
            vendor = item.get("vendor") or {}
            name = vendor.get("nama_toko") or item["vendor_id"]
            text = (
                f"Rank {item['rank']}: {name} with score {float(item['ranking_score']):.3f}"
                f" and distance {_format_km(item.get('distance_km'))}."
            )
            product = item.get("product_enrichment") or {}
            shipping = item.get("shipping") or {}
            text += (
                f" Product match status: {product.get('match_status', 'not_found')}."
                f" Shipping status: {shipping.get('status', 'unavailable')}."
            )
            vendor_explanations.append(text)
        limitations.append(
            "Deterministic explanation used because the LLM synthesis was unavailable; "
            "no product price, weight, stock, or shipping cost is assumed."
        )
        for item in recommendations:
            product = item.get("product_enrichment") or {}
            shipping = item.get("shipping") or {}
            if product.get("match_status") in {"not_found", "not_matched"}:
                limitations.append(
                    f"Product data for {item['vendor_id']} is incomplete or unavailable."
                )
            if shipping.get("status") not in {"available", "not_requested"}:
                limitations.append(
                    f"Shipping cost for {item['vendor_id']} is not available ({shipping.get('status')})."
                )
    else:
        summary = (
            f"{count} vendor direkomendasikan dalam urutan ranking deterministik yang sudah dikunci."
            if count
            else "Tidak ada vendor yang cocok dengan permintaan."
        )
        vendor_explanations = []
        limitations = []
        for item in recommendations:
            vendor = item.get("vendor") or {}
            name = vendor.get("nama_toko") or item["vendor_id"]
            text = (
                f"Peringkat {item['rank']}: {name} dengan skor {float(item['ranking_score']):.3f}"
                f" dan jarak {_format_km(item.get('distance_km'))}."
            )
            product = item.get("product_enrichment") or {}
            shipping = item.get("shipping") or {}
            text += (
                f" Status kecocokan produk: {product.get('match_status', 'not_found')}."
                f" Status pengiriman: {shipping.get('status', 'unavailable')}."
            )
            vendor_explanations.append(text)
        limitations.append(
            "Penjelasan disusun otomatis tanpa LLM karena sintesis tidak tersedia; "
            "harga produk, berat, stok, dan ongkos kirim tidak diasumsikan."
        )
        for item in recommendations:
            product = item.get("product_enrichment") or {}
            shipping = item.get("shipping") or {}
            if product.get("match_status") in {"not_found", "not_matched"}:
                limitations.append(
                    f"Data produk untuk {item['vendor_id']} belum lengkap atau tidak ditemukan."
                )
            if shipping.get("status") not in {"available", "not_requested"}:
                limitations.append(
                    f"Ongkos kirim untuk {item['vendor_id']} belum tersedia ({shipping.get('status')})."
                )

    if reason:
        limitations.append(f"Alasan fallback: {reason}.")
    limitations.append(
        "Skor ranking adalah hasil perhitungan sistem dan bukan jaminan kualitas atau legalitas vendor."
    )
    return RecommendationExplanation(
        summary=summary,
        vendor_explanations=vendor_explanations,
        limitations=limitations,
    ).model_dump(mode="json")


def build_synthesis_payload(state: ProcurementState) -> dict[str, Any]:
    """Data read-only yang boleh dibaca LLM untuk menyusun explanation."""
    request = state.get("request") or {}
    selected = state.get("selected_vendors") or []
    business = state.get("business_enrichment_results") or {}
    product = state.get("product_enrichment_results") or {}
    shipping = state.get("shipping_results") or {}

    recommendations = []
    for row in selected:
        vendor_id = str(row["vendor_id"])
        recommendations.append(
            {
                "vendor_id": vendor_id,
                "rank": row["rank"],
                "ranking_score": row["ranking_score"],
                "distance_km": row.get("distance_km"),
                "curation_status": row.get("curation_status", "VALID"),
                "score_breakdown": row.get("score_breakdown"),
                "vendor": row.get("vendor"),
                "business_enrichment": business.get(vendor_id),
                "product_enrichment": product.get(vendor_id),
                "shipping": shipping.get(vendor_id),
            }
        )
    # Deep copy: provider LLM menerima salinan read-only sehingga tidak bisa
    # memodifikasi vendor/rank/skor di state Python.
    return copy.deepcopy(
        {
            "request_id": state.get("request_id"),
            "request": {
                "product": request.get("product"),
                "top_k": request.get("top_k"),
                "weights": request.get("weights"),
                "language": request.get("language", "id"),
            },
            "recommendations": recommendations,
        }
    )


async def synthesize_response(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Panggil LLM provider (bila ada), validasi, atau pakai fallback."""
    deps = get_dependencies(config)
    selected = state.get("selected_vendors") or []
    if not selected:
        return {
            "explanation": {},
            "synthesis_metadata": {"source": "none", "reason": "NO_SELECTED_VENDORS"},
            "execution_trace": trace_entry(
                state, "synthesize_response", "skipped", reason="NO_SELECTED_VENDORS"
            ),
        }

    payload = build_synthesis_payload(state)
    language = str(payload["request"].get("language") or "id")
    errors = list(state.get("errors") or [])

    if deps.synthesis is None:
        reason = "LLM_SYNTHESIS_NOT_CONFIGURED"
        explanation = _build_fallback_explanation(payload, reason)
        return {
            "explanation": explanation,
            "synthesis_metadata": {"source": "deterministic_fallback", "reason": reason},
            "errors": errors,
            "execution_trace": trace_entry(
                state, "synthesize_response", "skipped", reason=reason
            ),
        }

    try:
        raw_explanation = await deps.synthesis(payload=payload, language=language)
        explanation = RecommendationExplanation.model_validate(raw_explanation)
        return {
            "explanation": explanation.model_dump(mode="json"),
            "synthesis_metadata": {"source": "llm", "reason": None},
            "errors": errors,
            "execution_trace": trace_entry(state, "synthesize_response", "ok", source="llm"),
        }
    except Exception as exc:  # noqa: BLE001 - fallback non-kritis (termasuk ValidationError)
        reason = f"{type(exc).__name__}: {exc}"
        errors.append(
            error_entry(
                "synthesize_response",
                "synthesis_failed",
                f"LLM synthesis gagal, memakai fallback deterministik: {reason}",
            )
        )
        explanation = _build_fallback_explanation(payload, type(exc).__name__)
        return {
            "explanation": explanation,
            "synthesis_metadata": {"source": "deterministic_fallback", "reason": reason},
            "errors": errors,
            "execution_trace": trace_entry(state, "synthesize_response", "fallback"),
        }
