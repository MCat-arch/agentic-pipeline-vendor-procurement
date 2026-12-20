"""Serializer respons publik rekomendasi.

Mengubah respons internal lengkap (``RecommendationResponseSchema``) menjadi
bentuk ringkas untuk frontend. Lapisan ini murni membaca data yang sudah
dihasilkan pipeline: tidak mengubah ranking, enrichment, shipping, maupun isi
log internal di MongoDB.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from app.schemas.response import AiDiscoveryResponse, PublicRecommendationResponse

_STATUS_MESSAGES = {
    "success": "Rekomendasi vendor berhasil dibuat.",
    "partial_success": "Rekomendasi vendor berhasil dibuat.",
    "no_recommendation": "Tidak ada vendor yang direkomendasikan untuk permintaan ini.",
    "validation_error": "Permintaan rekomendasi tidak valid.",
    "processing_error": "Pipeline rekomendasi gagal diproses.",
}


def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _integer(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _dict(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _etd_sort_key(etd: Any) -> tuple[int, float, float]:
    """Urutan etd: tersedia lebih dulu, lalu estimasi hari terkecil."""
    text = _clean_str(etd)
    if not text:
        return (1, math.inf, math.inf)
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if not numbers:
        return (1, math.inf, math.inf)
    low = float(numbers[0])
    high = float(numbers[1]) if len(numbers) > 1 else low
    return (0, low, high)


def _cheapest_options(shipping: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Maksimal 3 tarif termurah; harga sama diurutkan etd lalu urutan asli."""
    rates = shipping.get("rates") or []
    indexed = [
        (index, rate)
        for index, rate in enumerate(rates)
        if isinstance(rate, Mapping)
    ]
    indexed.sort(
        key=lambda pair: (
            _number(pair[1].get("total_price")) is None,
            _number(pair[1].get("total_price")) or 0.0,
            _etd_sort_key(pair[1].get("etd")),
            pair[0],
        )
    )
    options: list[dict[str, Any]] = []
    for _, rate in indexed[:3]:
        price = _number(rate.get("total_price"))
        if price is None:
            continue
        options.append(
            {
                "courier": _clean_str(rate.get("courier_name")),
                "service": _clean_str(rate.get("service_name")),
                "total_price": price,
                "etd": _clean_str(rate.get("etd")),
            }
        )
    return options


def _overall_business(statuses: list[Optional[str]]) -> Optional[str]:
    if not statuses:
        return None
    unique = set(statuses)
    if unique == {"success"}:
        return "success"
    if "success" in unique:
        return "partial"
    if len(unique) == 1:
        return next(iter(unique))
    return "failed"


def _overall_product(match_statuses: list[Optional[str]]) -> Optional[str]:
    if not match_statuses:
        return None
    unique = set(match_statuses)
    if unique == {"matched"}:
        return "success"
    if "matched" in unique or "partially_matched" in unique:
        return "partial"
    if unique == {"not_found"}:
        return "not_found"
    if len(unique) == 1:
        return next(iter(unique))
    return "partial"


def _overall_shipping(statuses: list[Optional[str]]) -> Optional[str]:
    if not statuses:
        return None
    unique = set(statuses)
    if unique == {"available"}:
        return "success"
    if "available" in unique:
        return "partial"
    if len(unique) == 1:
        return next(iter(unique))
    return "failed"


def _first_text(*values: Any) -> Optional[str]:
    for value in values:
        text = _clean_str(value)
        if text is not None:
            return text
    return None


def _limit_sentences(value: Any, max_sentences: int) -> Optional[str]:
    """Potong teks naratif agar tidak melebihi batas kalimat publik."""
    text = _clean_str(value)
    if text is None:
        return None
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return " ".join(parts[:max_sentences]).strip()


_DISTANCE_IN_TEXT_RE = re.compile(
    r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*km\b", re.IGNORECASE
)


def _align_reason_distance(value: Optional[str], distance_km: Optional[float]) -> Optional[str]:
    """Pastikan jarak numerik di reason sama dengan ``location.distance_km``."""
    if value is None or distance_km is None:
        return value

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        try:
            mentioned = float(token.replace(",", "."))
        except ValueError:
            return match.group(0)
        if math.isclose(mentioned, distance_km, rel_tol=0.0, abs_tol=0.005):
            return match.group(0)
        canonical = f"{distance_km:.2f}".rstrip("0").rstrip(".")
        if "," in token:
            canonical = canonical.replace(".", ",")
        return f"{canonical} km"

    return _DISTANCE_IN_TEXT_RE.sub(_replace, value)


def _format_vendor(item: Mapping[str, Any], index: int, reasons: list[Any]) -> dict[str, Any]:
    vendor = _dict(item.get("vendor"))
    business = _dict(item.get("business_enrichment"))
    product = _dict(item.get("product_enrichment"))
    shipping = _dict(item.get("shipping"))
    location = _dict(vendor.get("location"))
    reason = reasons[index] if index < len(reasons) else None
    distance_km = _number(vendor.get("distance_km"))
    if distance_km is None:
        distance_km = _number(vendor.get("jarak"))
    public_reason = _align_reason_distance(
        _limit_sentences(reason, 2), distance_km
    )

    return {
        "vendor_id": str(item.get("vendor_id") or ""),
        "rank": int(item["rank"]),
        "name": _clean_str(vendor.get("nama_toko")),
        "category": _clean_str(vendor.get("keyword")),
        "ranking_score": float(item["ranking_score"]),
        "location": {
            "address": _first_text(
                business.get("formatted_address"), location.get("address")
            ),
            "distance_km": distance_km,
        },
        "contact": {
            "phone": _first_text(business.get("phone"), vendor.get("telephone")),
            "website": _first_text(business.get("website"), vendor.get("website")),
        },
        "business": {
            "rating": _number(vendor.get("review")),
            "review_count": _integer(vendor.get("review_count")),
            "review_summary": _clean_str(vendor.get("review_summary")),
        },
        "product": {
            "match_status": _clean_str(product.get("match_status")),
            "product_name": _clean_str(product.get("matched_product_name")),
            "price": _number(product.get("unit_price")),
            "weight": _number(product.get("weight_per_unit_gram")),
            "stock": _clean_str(product.get("stock_status")),
        },
        "shipping": {
            "status": str(shipping.get("status") or "unavailable"),
            "cheapest_options": _cheapest_options(shipping),
        },
        "reason": public_reason,
    }


def format_public_recommendation_response(
    full_response: Mapping[str, Any],
) -> dict[str, Any]:
    """Konversi respons internal lengkap menjadi respons publik ringkas."""
    full = _dict(full_response)
    status = str(full.get("status") or "")
    message = _STATUS_MESSAGES.get(status, "Status rekomendasi tidak diketahui.")
    recommendations = [
        item for item in (full.get("recommendations") or []) if isinstance(item, Mapping)
    ]
    explanation = _dict(full.get("explanation"))
    reasons = list(explanation.get("vendor_explanations") or [])

    vendors = [
        _format_vendor(item, index, reasons)
        for index, item in enumerate(recommendations)
    ]
    business_statuses = [
        _clean_str(_dict(item.get("business_enrichment")).get("status"))
        for item in recommendations
    ]
    product_statuses = [
        _clean_str(_dict(item.get("product_enrichment")).get("match_status"))
        for item in recommendations
    ]
    shipping_statuses = [
        _clean_str(_dict(item.get("shipping")).get("status"))
        for item in recommendations
    ]

    payload = {
        "request_id": str(full.get("request_id") or ""),
        "status": status,
        "message": message,
        "summary": {
            "total_vendors": len(vendors),
            "recommendation": _limit_sentences(explanation.get("summary"), 3),
        },
        "vendors": vendors,
        "metadata": {
            "business_enrichment": _overall_business(business_statuses),
            "product_enrichment": _overall_product(product_statuses),
            "shipping_enrichment": _overall_shipping(shipping_statuses),
        },
    }
    return PublicRecommendationResponse.model_validate(payload).model_dump(mode="json")


def _review_sort_key(entry: Mapping[str, Any]) -> tuple[int, float]:
    """Timestamp ISO terbaru di depan; item tanpa timestamp valid di belakang."""
    raw_ts = entry.get("tanggal_review")
    if not raw_ts:
        return (1, 0.0)
    try:
        parsed = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return (1, 0.0)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (0, -parsed.timestamp())


def _latest_reviews(raw_reviews: Any, max_reviews: int = 10) -> list[dict[str, Any]]:
    """Ambil maksimal ``max_reviews`` ulasan terbaru (defense-in-depth)."""
    if isinstance(raw_reviews, str):
        try:
            raw_reviews = json.loads(raw_reviews)
        except (TypeError, ValueError):
            return []
    if not isinstance(raw_reviews, list):
        return []
    reviews = [dict(item) for item in raw_reviews if isinstance(item, Mapping)]
    reviews.sort(key=_review_sort_key)
    return reviews[:max_reviews] if max_reviews > 0 else []


def _vendor_record(item: Mapping[str, Any]) -> dict[str, Any]:
    """Susun dokumen ``vendors`` lengkap dari vendor + hasil enrichment."""
    vendor = _dict(item.get("vendor"))
    business = _dict(item.get("business_enrichment"))
    location = _dict(vendor.get("location"))
    latitude = _number(location.get("latitude"))
    longitude = _number(location.get("longitude"))
    if latitude is None or longitude is None:
        raise ValueError("Vendor tidak memiliki koordinat lokasi yang valid")
    distance_km = _number(vendor.get("distance_km"))
    if distance_km is None:
        distance_km = _number(vendor.get("jarak"))
    keakuratan = _number(vendor.get("keakuratan"))
    if keakuratan is None:
        keakuratan = _number(vendor.get("curation_keakuratan"))
    place_id = _clean_str(vendor.get("place_id"))
    source = _clean_str(vendor.get("source")) or "google_places"
    return {
        "id": str(vendor.get("id") or item.get("vendor_id") or ""),
        "keyword": _clean_str(vendor.get("keyword")) or "",
        "nama_toko": _clean_str(vendor.get("nama_toko")) or "",
        "tipe_toko": _clean_str(vendor.get("tipe_toko")),
        "keakuratan": keakuratan,
        "jarak": distance_km,
        "review": _number(vendor.get("review")),
        "review_count": _integer(vendor.get("review_count")),
        "review_user": _latest_reviews(vendor.get("review_user"), 10),
        "jam_buka": _clean_str(vendor.get("jam_buka")),
        "website": _first_text(vendor.get("website"), business.get("website")),
        "telephone": _first_text(
            vendor.get("telephone"), business.get("phone")
        ),
        "link_gmaps": _clean_str(vendor.get("link_gmaps")),
        "place_id": place_id,
        "source": source,
        "location": {
            "latitude": latitude,
            "longitude": longitude,
            "geo": {"type": "Point", "coordinates": [longitude, latitude]},
            "address": _first_text(
                business.get("formatted_address"), location.get("address")
            ),
            "city": _first_text(business.get("city"), location.get("city")),
            "district_name": _first_text(
                business.get("district_name"), location.get("district_name")
            ),
            "district_code": _first_text(
                business.get("district_code"), location.get("district_code")
            ),
        },
    }


def format_ai_discovery_response(
    full_response: Mapping[str, Any],
) -> dict[str, Any]:
    """Konversi respons internal menjadi ``AiDiscoveryResponse`` + vendor_record."""
    full = _dict(full_response)
    status = str(full.get("status") or "")
    message = _STATUS_MESSAGES.get(status, "Status rekomendasi tidak diketahui.")
    recommendations = [
        item for item in (full.get("recommendations") or []) if isinstance(item, Mapping)
    ]
    explanation = _dict(full.get("explanation"))
    reasons = list(explanation.get("vendor_explanations") or [])

    vendors = [
        {
            **_format_vendor(item, index, reasons),
            "vendor_record": _vendor_record(item),
        }
        for index, item in enumerate(recommendations)
    ]
    business_statuses = [
        _clean_str(_dict(item.get("business_enrichment")).get("status"))
        for item in recommendations
    ]
    product_statuses = [
        _clean_str(_dict(item.get("product_enrichment")).get("match_status"))
        for item in recommendations
    ]
    shipping_statuses = [
        _clean_str(_dict(item.get("shipping")).get("status"))
        for item in recommendations
    ]

    payload = {
        "request_id": str(full.get("request_id") or ""),
        "status": status,
        "message": message,
        "summary": {
            "total_vendors": len(vendors),
            "recommendation": _limit_sentences(explanation.get("summary"), 3),
        },
        "vendors": vendors,
        "metadata": {
            "mode": "ai_discovery",
            "business_enrichment": _overall_business(business_statuses),
            "product_enrichment": _overall_product(product_statuses),
            "shipping_enrichment": _overall_shipping(shipping_statuses),
        },
    }
    return AiDiscoveryResponse.model_validate(payload).model_dump(mode="json")
