"""Node 11: penyusunan explanation (LLM opsional + fallback deterministik).

Node ini hanya menyusun teks penjelasan dari data yang sudah dibekukan dan
tervalidasi. Ia tidak pernah mengubah urutan, rank, skor, atau daftar vendor.
Bila provider LLM belum dikonfigurasi/gagal, fallback deterministik dipakai
dan status akhir menjadi ``partial_success``.
"""

import asyncio
import copy
import math
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agents.review_summarizer import (
    REVIEW_NOT_AVAILABLE_NOTE,
    REVIEW_SUMMARY_UNAVAILABLE_NOTE,
    extract_usable_reviews,
    review_note,
)
from app.graph.deps import get_dependencies
from app.graph.nodes.common import error_entry, trace_entry
from app.graph.state import ProcurementState
from app.schemas.response import RecommendationExplanation


def _structured_distance_km(item: dict[str, Any]) -> float | None:
    """Jarak terstruktur yang sama dengan ``location.distance_km`` publik."""
    vendor = item.get("vendor") or {}
    raw = vendor.get("distance_km")
    if raw is None:
        raw = vendor.get("jarak")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _format_distance(distance_km: float, language: str) -> str:
    text = f"{distance_km:.6f}".rstrip("0").rstrip(".")
    if language == "id":
        text = text.replace(".", ",")
    return f"{text} km"


def _format_rating(value: Any, language: str) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    text = f"{number:.2f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") if language == "id" else text


def _format_count(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return str(int(number))


def _join_clauses(clauses: list[str], language: str) -> str:
    if len(clauses) == 1:
        return clauses[0]
    conjunction = "dan" if language == "id" else "and"
    if len(clauses) == 2:
        return f"{clauses[0]} {conjunction} {clauses[1]}"
    return ", ".join(clauses[:-1]) + f", {conjunction} " + clauses[-1]


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _recommendation_rank(item: dict[str, Any], index: int) -> int:
    try:
        rank = int(item.get("rank"))
    except (TypeError, ValueError):
        return index + 1
    return rank if rank >= 1 else index + 1


def _vendor_name(item: dict[str, Any]) -> str:
    vendor = item.get("vendor") or {}
    name = str(vendor.get("nama_toko") or item.get("vendor_id") or "").strip()
    return name or "Vendor"


def _product_completeness(item: dict[str, Any]) -> str:
    """Klasifikasi kelengkapan produk sesuai aturan data aktual."""
    product = item.get("product_enrichment") or {}
    status = str(product.get("match_status") or "").strip().lower()
    if status == "matched" and all(
        _has_value(product.get(field))
        for field in (
            "matched_product_name",
            "unit_price",
            "weight_per_unit_gram",
            "stock_status",
        )
    ):
        return "complete"
    if status == "partially_matched":
        return "partial"
    if status in {"not_found", "not_matched"}:
        return "not_found"
    return "incomplete"


def _product_phrase(
    item: dict[str, Any], language: str, *, capitalize: bool = False
) -> str:
    kind = _product_completeness(item)
    if language == "en":
        phrases = {
            "complete": "its product data is complete and matches the request",
            "partial": (
                "its product data only partially matches, so price, weight, and "
                "stock need confirmation"
            ),
            "not_found": (
                "its product data has not been found, so price and availability "
                "need confirmation"
            ),
            "incomplete": "its product data is not complete yet",
        }
    else:
        phrases = {
            "complete": "data produknya sudah lengkap dan cocok dengan permintaan",
            "partial": (
                "data produknya baru cocok sebagian, sehingga harga, berat, dan "
                "stok perlu dikonfirmasi"
            ),
            "not_found": (
                "data produknya belum ditemukan, sehingga harga dan ketersediaan "
                "perlu dikonfirmasi"
            ),
            "incomplete": "data produknya belum lengkap",
        }
    text = phrases[kind]
    return text[0].upper() + text[1:] if capitalize else text


def _rank_text(rank: int, total: int, language: str) -> str:
    if language == "en":
        return f"rank {rank} of {total}" if total > 1 else f"rank {rank}"
    return f"peringkat {rank} dari {total}" if total > 1 else f"peringkat {rank}"


def _shipping_phrase(item: dict[str, Any], language: str) -> str | None:
    shipping = item.get("shipping") or {}
    status = str(shipping.get("status") or "").strip().lower()
    if status == "available":
        return "shipping options are available" if language == "en" else "pilihan pengiriman tersedia"
    if status == "not_requested":
        return "shipping was not requested" if language == "en" else "pengiriman tidak diminta"
    if status:
        return (
            "shipping information is not available yet"
            if language == "en"
            else "informasi pengiriman belum tersedia"
        )
    return None


def _build_grounded_summary(payload: dict[str, Any], language: str) -> str:
    recommendations = payload.get("recommendations") or []
    count = len(recommendations)
    if not recommendations:
        return (
            "No vendor matched the request."
            if language == "en"
            else "Tidak ada vendor yang cocok dengan permintaan."
        )

    top_index = min(
        range(count),
        key=lambda idx: (
            _recommendation_rank(recommendations[idx], idx),
            idx,
        ),
    )
    top = recommendations[top_index]
    top_rank = _recommendation_rank(top, top_index)
    rank_text = _rank_text(top_rank, count, language)
    product_text = _product_phrase(top, language)
    if language == "en":
        first = (
            f"{_vendor_name(top)} is the main recommendation ({rank_text}); "
            f"{product_text}."
        )
        if count == 1:
            return first
        complete_count = sum(
            _product_completeness(item) == "complete" for item in recommendations
        )
        if complete_count == count:
            second = "All vendors in the list have complete product data."
        elif complete_count == 0:
            second = "No vendor in the list has complete product data yet."
        else:
            second = (
                f"{complete_count} of {count} vendors have complete product data; "
                "the rest still need confirmation."
            )
    else:
        first = (
            f"{_vendor_name(top)} menjadi rekomendasi utama ({rank_text}); "
            f"{product_text}."
        )
        if count == 1:
            return first
        complete_count = sum(
            _product_completeness(item) == "complete" for item in recommendations
        )
        if complete_count == count:
            second = "Seluruh vendor dalam daftar memiliki data produk yang sudah lengkap."
        elif complete_count == 0:
            second = "Belum ada vendor dalam daftar yang data produknya lengkap."
        else:
            second = (
                f"{complete_count} dari {count} vendor sudah memiliki data produk "
                "yang lengkap; sisanya masih perlu dikonfirmasi."
            )
    return f"{first} {second}"


def _build_grounded_vendor_reason(
    item: dict[str, Any], index: int, total: int, language: str
) -> str:
    vendor = item.get("vendor") or {}
    name = _vendor_name(item)
    rank_text = _rank_text(_recommendation_rank(item, index), total, language)
    rating = _format_rating(vendor.get("review"), language)
    review_count = _format_count(vendor.get("review_count"))
    distance_km = _structured_distance_km(item)
    clauses: list[str] = []

    if language == "en":
        if rating is not None and review_count is not None:
            clauses.append(
                f"a Google Maps rating of {rating} from {review_count} reviews"
            )
        elif rating is not None:
            clauses.append(f"a Google Maps rating of {rating}")
        elif review_count is not None:
            clauses.append(f"{review_count} Google Maps reviews")
        if distance_km is not None:
            clauses.append(
                f"a distance of {_format_distance(distance_km, language)} "
                "from your location"
            )
        first = (
            f"{name} is at {rank_text} with {_join_clauses(clauses, language)}."
            if clauses
            else f"{name} is at {rank_text}."
        )
    else:
        if rating is not None and review_count is not None:
            clauses.append(
                f"rating Google Maps {rating} dari {review_count} ulasan"
            )
        elif rating is not None:
            clauses.append(f"rating Google Maps {rating}")
        elif review_count is not None:
            clauses.append(f"{review_count} ulasan Google Maps")
        if distance_km is not None:
            clauses.append(
                f"berjarak {_format_distance(distance_km, language)} dari lokasi Anda"
            )
        first = (
            f"{name} berada di {rank_text} dengan {_join_clauses(clauses, language)}."
            if clauses
            else f"{name} berada di {rank_text}."
        )

    second = _product_phrase(item, language, capitalize=True)
    shipping_text = _shipping_phrase(item, language)
    if shipping_text:
        second = f"{second}; {shipping_text}"
    return f"{first} {second}."


def _build_grounded_vendor_explanations(
    payload: dict[str, Any], language: str
) -> list[str]:
    recommendations = payload.get("recommendations") or []
    total = len(recommendations)
    return [
        _build_grounded_vendor_reason(item, index, total, language)
        for index, item in enumerate(recommendations)
    ]


def _build_fallback_limitations(
    payload: dict[str, Any], reason: str | None, language: str
) -> list[str]:
    recommendations = payload.get("recommendations") or []
    limitations: list[str] = []
    for item in recommendations:
        product = item.get("product_enrichment") or {}
        shipping = item.get("shipping") or {}
        if _product_completeness(item) in {"partial", "not_found", "incomplete"}:
            if language == "en":
                limitations.append(
                    f"Product data for {item['vendor_id']} is incomplete or unavailable."
                )
            else:
                limitations.append(
                    f"Data produk untuk {item['vendor_id']} belum lengkap atau tidak ditemukan."
                )
        if shipping.get("status") not in {"available", "not_requested"}:
            if language == "en":
                limitations.append(
                    f"Shipping cost for {item['vendor_id']} is not available ({shipping.get('status')})."
                )
            else:
                limitations.append(
                    f"Ongkos kirim untuk {item['vendor_id']} belum tersedia ({shipping.get('status')})."
                )
    if language == "en":
        limitations.append(
            "Deterministic explanation used because the LLM synthesis was unavailable; "
            "no product price, weight, stock, or shipping cost is assumed."
        )
    else:
        limitations.append(
            "Penjelasan disusun otomatis tanpa LLM karena sintesis tidak tersedia; "
            "harga produk, berat, stok, dan ongkos kirim tidak diasumsikan."
        )

    if reason:
        limitations.append(f"Alasan fallback: {reason}.")
    limitations.append(
        "The ranking score is calculated by the system and is not a guarantee of vendor quality or legality."
        if language == "en"
        else "Skor ranking adalah hasil perhitungan sistem dan bukan jaminan kualitas atau legalitas vendor."
    )
    return limitations


def _build_fallback_explanation(
    payload: dict[str, Any], reason: str | None = None
) -> dict[str, Any]:
    """Penjelasan deterministik dari data tervalidasi, tanpa klaim baru."""
    language = payload.get("request", {}).get("language", "id")
    language = "en" if language == "en" else "id"
    return RecommendationExplanation(
        summary=_build_grounded_summary(payload, language),
        vendor_explanations=_build_grounded_vendor_explanations(payload, language),
        limitations=_build_fallback_limitations(payload, reason, language),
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
                "distance_km": _structured_distance_km(row),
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


async def _build_review_summaries(
    selected: list[dict[str, Any]],
    *,
    language: str,
    summarizer: Any,
    request_id: str | None = None,
    business_results: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Ringkasan review per vendor; tidak pernah menggagalkan respons.

    Vendor tanpa review tidak dikirim ke LLM dan langsung mendapat keterangan
    deterministik agar LLM tidak mengarang kesimpulan.
    """
    business_results = business_results or {}
    vendor_payloads: list[dict[str, Any]] = []
    for row in selected:
        vendor_id = str(row.get("vendor_id") or "")
        if not vendor_id:
            continue
        vendor = row.get("vendor") or {}
        reviews = extract_usable_reviews(vendor.get("review_user"))
        if not reviews:
            # Vendor Google Places tidak memiliki review_user di kandidat awal;
            # teks ulasan (maks. 5) diambil lewat Business Enrichment.
            business = business_results.get(vendor_id) or {}
            reviews = extract_usable_reviews(business.get("reviews"))
        vendor_payloads.append(
            {
                "vendor_id": vendor_id,
                "nama_toko": vendor.get("nama_toko"),
                "reviews": reviews,
            }
        )

    fallback_notes = {
        item["vendor_id"]: review_note(
            REVIEW_SUMMARY_UNAVAILABLE_NOTE
            if item["reviews"]
            else REVIEW_NOT_AVAILABLE_NOTE,
            language,
        )
        for item in vendor_payloads
    }
    if summarizer is None:
        return fallback_notes

    try:
        raw_summaries = await summarizer(
            vendors=vendor_payloads, language=language, request_id=request_id
        )
    except Exception:  # noqa: BLE001 - ringkasan review bersifat non-kritis
        return fallback_notes
    if not isinstance(raw_summaries, dict):
        return fallback_notes

    summaries: dict[str, str] = {}
    for item in vendor_payloads:
        vendor_id = item["vendor_id"]
        if not item["reviews"]:
            # Vendor tanpa review tidak boleh mendapat kesimpulan apa pun.
            summaries[vendor_id] = fallback_notes[vendor_id]
            continue
        value = raw_summaries.get(vendor_id)
        summaries[vendor_id] = (
            value.strip() if isinstance(value, str) and value.strip() else fallback_notes[vendor_id]
        )
    return summaries


async def synthesize_response(
    state: ProcurementState, config: RunnableConfig
) -> dict[str, Any]:
    """Panggil LLM provider (bila ada), validasi, atau pakai fallback."""
    deps = get_dependencies(config)
    selected = state.get("selected_vendors") or []
    if not selected:
        return {
            "explanation": {},
            "review_summaries": {},
            "synthesis_metadata": {"source": "none", "reason": "NO_SELECTED_VENDORS"},
            "execution_trace": trace_entry(
                state, "synthesize_response", "skipped", reason="NO_SELECTED_VENDORS"
            ),
        }

    payload = build_synthesis_payload(state)
    language = str(payload["request"].get("language") or "id")
    request_id = str(state.get("request_id") or "") or None
    errors = list(state.get("errors") or [])

    # Dijalankan bersamaan dengan sintesis explanation; kegagalannya tidak
    # mengubah status respons atau data lain.
    summaries_task = asyncio.create_task(
        _build_review_summaries(
            selected,
            language=language,
            summarizer=deps.review_summarizer,
            request_id=request_id,
            business_results=state.get("business_enrichment_results") or {},
        )
    )

    if deps.synthesis is None:
        reason = "LLM_SYNTHESIS_NOT_CONFIGURED"
        explanation = _build_fallback_explanation(payload, reason)
        return {
            "explanation": explanation,
            "review_summaries": await summaries_task,
            "synthesis_metadata": {"source": "deterministic_fallback", "reason": reason},
            "errors": errors,
            "execution_trace": trace_entry(
                state, "synthesize_response", "skipped", reason=reason
            ),
        }

    try:
        raw_explanation = await deps.synthesis(payload=payload, language=language)
        llm_explanation = RecommendationExplanation.model_validate(raw_explanation)
        # Nilai ranking, rating, jarak, dan status produk selalu diambil dari
        # data terstruktur; LLM hanya menyumbang catatan batasan.
        grounded_language = "en" if language == "en" else "id"
        explanation = RecommendationExplanation(
            summary=_build_grounded_summary(payload, grounded_language),
            vendor_explanations=_build_grounded_vendor_explanations(
                payload, grounded_language
            ),
            limitations=llm_explanation.limitations,
        ).model_dump(mode="json")
        return {
            "explanation": explanation,
            "review_summaries": await summaries_task,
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
            "review_summaries": await summaries_task,
            "synthesis_metadata": {"source": "deterministic_fallback", "reason": reason},
            "errors": errors,
            "execution_trace": trace_entry(state, "synthesize_response", "fallback"),
        }
