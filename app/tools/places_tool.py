"""Google Places API (New) v1: fallback discovery & Business Enrichment."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import quote

import httpx

from app.services.quota_service import QuotaService, get_quota_service

# Field mask sengaja dibatasi pada field esensial (docs/04 §3) agar hemat SKU.
ESSENTIAL_FIELD_MASK = ",".join(
    [
        "places.id",
        "places.displayName",
        "places.formattedAddress",
        "places.location",
        "places.rating",
        "places.userRatingCount",
        "places.websiteUri",
        "places.nationalPhoneNumber",
        "places.regularOpeningHours",
        # Dibutuhkan normalisasi kandidat & aturan pre-kurasi external-rule-v1
        # (business_status + tipe kategori). Tanpa field ini kandidat eksternal
        # selalu kehilangan status operasional dan tipe tokonya.
        "places.businessStatus",
        "places.types",
        "places.primaryTypeDisplayName",
        # Ulasan dipakai untuk vendor_record (maks. 10 terbaru) & ringkasan AI.
        "places.reviews",
    ]
)
DETAILS_FIELD_MASK = ",".join(
    field.removeprefix("places.") for field in ESSENTIAL_FIELD_MASK.split(",")
)
MAX_DISCOVERY_REVIEWS = 10
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


class PlacesAPIError(RuntimeError):
    """Kegagalan Google Places; pesan tidak pernah memuat API key."""

    def __init__(self, message: str, *, http_status: Optional[int] = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class PlacesNotConfiguredError(PlacesAPIError):
    pass


def _text(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        value = value.get("text")
    if value in (None, ""):
        return None
    return str(value).strip() or None


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _integer(value: Any) -> Optional[int]:
    number = _number(value)
    return None if number is None else int(number)


def _opening_hours(place: dict[str, Any]) -> list[str]:
    regular = place.get("regularOpeningHours")
    if not isinstance(regular, dict):
        return []
    descriptions = regular.get("weekdayDescriptions")
    if isinstance(descriptions, list):
        return [str(item).strip() for item in descriptions if str(item).strip()]
    return []


def _review_sort_key(entry: dict[str, Any]) -> tuple[int, float]:
    """Kunci urut: timestamp ISO terbaru di depan, tanpa timestamp di belakang."""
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


def _normalize_reviews(
    place: dict[str, Any], max_reviews: int = MAX_DISCOVERY_REVIEWS
) -> list[dict[str, Any]]:
    """Ubah ``reviews`` Google Places menjadi format 6 key ``review_user`` dataset.

    Urutakan menurun berdasarkan ``tanggal_review`` (ISO terbaru lebih dulu,
    item tanpa timestamp di belakang) lalu potong maksimal ``max_reviews``.
    """
    raw_reviews = place.get("reviews")
    if not isinstance(raw_reviews, list):
        return []
    reviews: list[dict[str, Any]] = []
    for item in raw_reviews:
        if not isinstance(item, dict):
            continue
        author = (
            item.get("authorAttribution")
            if isinstance(item.get("authorAttribution"), dict)
            else {}
        )
        text = _text(item.get("text")) or _text(item.get("originalText"))
        reviews.append(
            {
                "nama": _text(author.get("displayName")),
                "foto_profil": _text(author.get("photoUri")),
                "rating": _number(item.get("rating")),
                "isi_review": text,
                "tanggal_review": _text(item.get("publishTime")),
                "foto_ulasan": None,
            }
        )
    reviews.sort(key=_review_sort_key)
    if max_reviews <= 0:
        return []
    return reviews[:max_reviews]


def place_to_business_details(place: dict[str, Any]) -> dict[str, Any]:
    """Konversi resource Place Details menjadi field bisnis terstruktur."""
    location = place.get("location") if isinstance(place.get("location"), dict) else {}
    return {
        "place_id": _text(place.get("id")),
        "display_name": _text(place.get("displayName")),
        "formatted_address": _text(place.get("formattedAddress")),
        "phone": _text(place.get("nationalPhoneNumber")),
        "website": _text(place.get("websiteUri")),
        "opening_hours": _opening_hours(place),
        "latitude": _number(location.get("latitude")),
        "longitude": _number(location.get("longitude")),
        "rating": _number(place.get("rating")),
        "review_count": _integer(place.get("userRatingCount")),
        "business_status": _text(place.get("businessStatus")),
        "reviews": _normalize_reviews(place),
    }


def place_to_vendor_candidate(
    place: dict[str, Any],
    *,
    keyword: str,
    max_distance_km: float = 25.0,
) -> Optional[dict[str, Any]]:
    """Normalisasi kandidat Places menjadi 13 kolom vendor + metadata sistem."""
    place_id = _text(place.get("id"))
    location = place.get("location") if isinstance(place.get("location"), dict) else {}
    latitude = _number(location.get("latitude"))
    longitude = _number(location.get("longitude"))
    if not place_id or latitude is None or longitude is None:
        return None
    name = _text(place.get("displayName")) or "(tanpa nama)"
    hours = _opening_hours(place)
    primary = _text(place.get("primaryTypeDisplayName"))
    types = place.get("types") if isinstance(place.get("types"), list) else []
    tipe = primary or ", ".join(str(item) for item in types[:2]) or None
    return {
        # 13 kolom standar
        "id": f"gp:{place_id}",
        "keyword": keyword,
        "nama_toko": name,
        "tipe_toko": tipe,
        "keakuratan": None,
        "jarak": None,
        "review": _number(place.get("rating")),
        "review_count": _integer(place.get("userRatingCount")),
        "review_user": _normalize_reviews(place),
        "jam_buka": "\n".join(hours) if hours else None,
        "website": _text(place.get("websiteUri")),
        "telephone": _text(place.get("nationalPhoneNumber")),
        "link_gmaps": f"https://www.google.com/maps/place/?q=place_id:{place_id}",
        # metadata sistem
        "place_id": place_id,
        "source": "google_places",
        "location": {
            "latitude": latitude,
            "longitude": longitude,
            "geo": {"type": "Point", "coordinates": [longitude, latitude]},
            "address": _text(place.get("formattedAddress")),
            "city": None,
            "district_name": None,
            "district_code": None,
        },
        "vector_score": None,
        "business_status": _text(place.get("businessStatus")),
        "types": [str(item) for item in types],
        "distance_km": None,
        "max_distance_km": max_distance_km,
    }


class GooglePlacesClient:
    """Klien httpx untuk Places API New (``places:searchText`` & Details)."""

    provider_name = "google_places"

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://places.googleapis.com/v1",
        timeout_sec: float = 8.0,
        max_retries: int = 1,
        retry_backoff_sec: float = 0.2,
        client: Optional[httpx.AsyncClient] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        quota_service: Optional[QuotaService] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self._client = client
        self._transport = transport
        self.quota = quota_service or get_quota_service()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _make_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_sec), transport=self._transport
        )

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        field_mask: str,
        json_body: Optional[dict[str, Any]] = None,
        vendor_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.configured:
            raise PlacesNotConfiguredError("GOOGLE_PLACES_API_KEY belum dikonfigurasi")
        headers = {
            "X-Goog-Api-Key": self.api_key,
            "X-Goog-FieldMask": field_mask,
            "Accept": "application/json",
        }
        owns_client = self._client is None

        async def attempt() -> httpx.Response:
            client = self._make_client()
            try:
                return await client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=self.timeout_sec,
                )
            finally:
                if owns_client:
                    await client.aclose()

        for index in range(self.max_retries + 1):
            has_more = index < self.max_retries
            try:
                response = await attempt()
            except httpx.TimeoutException as exc:
                if has_more:
                    self.quota.record(
                        provider="google_places",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": "timeout"},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="google_places",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="timeout",
                )
                raise PlacesAPIError("PLACES_REQUEST_TIMEOUT") from exc
            except httpx.HTTPError as exc:
                if has_more:
                    self.quota.record(
                        provider="google_places",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": type(exc).__name__},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="google_places",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": type(exc).__name__},
                )
                raise PlacesAPIError("PLACES_NETWORK_ERROR") from exc

            if response.status_code in TRANSIENT_STATUS_CODES and has_more:
                self.quota.record(
                    provider="google_places",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="retry",
                    metadata={"http_status": response.status_code},
                )
                if self.retry_backoff_sec > 0:
                    await asyncio.sleep(self.retry_backoff_sec)
                continue

            if response.status_code >= 400:
                self.quota.record(
                    provider="google_places",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"http_status": response.status_code},
                )
                raise PlacesAPIError(
                    f"PLACES_HTTP_{response.status_code}",
                    http_status=response.status_code,
                )

            try:
                data = response.json()
            except ValueError as exc:
                self.quota.record(
                    provider="google_places",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "invalid_json"},
                )
                raise PlacesAPIError("PLACES_INVALID_RESPONSE") from exc
            if not isinstance(data, dict):
                self.quota.record(
                    provider="google_places",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "invalid_response"},
                )
                raise PlacesAPIError("PLACES_INVALID_RESPONSE")
            self.quota.record(
                provider="google_places",
                vendor_id=vendor_id,
                request_id=request_id,
                status="success",
                metadata={"operation": "details" if "/places/" in url else "search"},
            )
            return data
        raise PlacesAPIError("PLACES_NETWORK_ERROR")

    async def search_text(
        self,
        *,
        query: str,
        latitude: float,
        longitude: float,
        radius_m: float = 25000.0,
        max_results: int = 5,
        language_code: str = "id",
        vendor_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        url = f"{self.base_url}/places:searchText"
        radius = int(min(50000.0, max(100.0, float(radius_m))))
        body = {
            "textQuery": query,
            "maxResultCount": max(1, min(20, int(max_results))),
            "languageCode": language_code,
            "locationBias": {
                "circle": {
                    "center": {"latitude": float(latitude), "longitude": float(longitude)},
                    "radius": radius,
                }
            },
        }
        data = await self._request_json(
            "POST",
            url,
            field_mask=ESSENTIAL_FIELD_MASK,
            json_body=body,
            vendor_id=vendor_id,
            request_id=request_id,
        )
        places = data.get("places")
        if places is None:
            return []
        if not isinstance(places, list):
            raise PlacesAPIError("PLACES_INVALID_RESPONSE")
        return [item for item in places if isinstance(item, dict)]

    async def get_place_details(
        self,
        place_id: str,
        *,
        language_code: str = "id",
        vendor_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not place_id or not str(place_id).strip():
            raise PlacesAPIError("PLACE_ID_REQUIRED")
        safe_id = quote(str(place_id).strip(), safe="")
        url = f"{self.base_url}/places/{safe_id}?languageCode={quote(language_code)}"
        data = await self._request_json(
            "GET",
            url,
            field_mask=DETAILS_FIELD_MASK,
            vendor_id=vendor_id,
            request_id=request_id,
        )
        # Resource Details mengembalikan field langsung (tanpa pembungkus).
        if isinstance(data.get("place"), dict):
            data = data["place"]
        return place_to_business_details(data)

    async def discover_candidates(
        self,
        *,
        request: dict[str, Any],
        needed: int,
        valid_count: int,
    ) -> list[dict[str, Any]]:
        """Provider discovery sesuai konvensi ``GraphDependencies``."""
        if needed <= 0:
            return []
        product = request.get("product") or {}
        location = request.get("user_location") or {}
        keyword = str(product.get("keyword") or product.get("category") or "").strip()
        if not keyword:
            return []
        max_distance_km = float(request.get("max_distance_km", 25.0))
        address_text = str(location.get("address_text") or "").strip()
        query_parts = [keyword]
        if address_text:
            query_parts.append(address_text)
        query = " ".join(query_parts)
        places = await self.search_text(
            query=query,
            latitude=float(location["latitude"]),
            longitude=float(location["longitude"]),
            radius_m=max(1000.0, max_distance_km * 1000.0),
            max_results=max(5, min(20, int(needed) * 2)),
            request_id=request.get("_request_id"),
        )
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for place in places:
            candidate = place_to_vendor_candidate(
                place, keyword=keyword, max_distance_km=max_distance_km
            )
            if candidate and candidate["place_id"] not in seen:
                seen.add(candidate["place_id"])
                candidates.append(candidate)
            if len(candidates) >= max(1, int(needed)):
                break
        return candidates
