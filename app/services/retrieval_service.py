"""Retrieval kandidat internal (Atlas Vector Search) dan normalisasi kandidat.

Kontrak docs/03:
- ``retrieve_internal_vendors``: ``$vectorSearch`` pada ``vendors.embedding``
  lalu filter jarak Haversine terhadap ``user_location``.
- ``normalize_candidates``: validasi ke ``VendorSchema`` 13 kolom standar dan
  deduplikasi berdasarkan ``vendor_id``/``place_id``.

Bila embedding atau ``$vectorSearch`` gagal (mis. index belum dibuat di
lingkungan lokal), retrieval turun ke ``$geoNear`` dan mencatat alasannya di
metadata. Kegagalan MongoDB sendiri tidak ditelan di sini.
"""

import asyncio
import copy
import logging
from typing import Any, Iterable, Mapping, Optional, Protocol

from pydantic import ValidationError

from app.schemas.vendor import VendorSchema
from app.utils.distance import haversine_km

logger = logging.getLogger(__name__)

VECTOR_LIMIT_MULTIPLIER = 10
MIN_VECTOR_CANDIDATES = 20
DEFAULT_GEO_LIMIT = 50

_HEAVY_KEYS = {"_id", "embedding", "embedding_text", "distance_m", "vector_score"}


class EmbeddingProvider(Protocol):
    async def embed_query(self, text: str) -> list[float]:  # pragma: no cover
        ...


class FastEmbedQueryEmbedder:
    """Embedding query lokal dengan model yang sama seperti saat seeding.

    Model dimuat malas (lazy) dan proses embedding dijalankan di thread agar
    tidak memblokir event loop FastAPI.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def _embed_sync(self, text: str) -> list[float]:
        vectors = list(self._get_model().embed([text]))
        if not vectors:
            raise RuntimeError("Model embedding mengembalikan vektor kosong")
        return [float(x) for x in vectors[0]]

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, text)


def build_retrieval_query_text(request: Mapping[str, Any]) -> str:
    """Teks query semantik dari produk + kategori + spesifikasi user."""
    product = request.get("product") or {}
    parts = [
        str(product.get("keyword") or "").strip(),
        str(product.get("category") or "").strip(),
    ]
    specifications = product.get("specifications") or {}
    for key, value in specifications.items():
        if value:
            parts.append(f"{key} {value}")
    return " ".join(part for part in parts if part).strip()


def vendor_distance_km(
    vendor: Mapping[str, Any], user_location: Mapping[str, Any]
) -> Optional[float]:
    """Jarak user ke vendor: utamakan ``distance_km`` geoNear, lalu Haversine."""
    if vendor.get("distance_km") is not None:
        try:
            return max(0.0, float(vendor["distance_km"]))
        except (TypeError, ValueError):
            pass

    location = vendor.get("location") or {}
    lat = location.get("latitude")
    lon = location.get("longitude")
    if lat is None or lon is None:
        return None
    try:
        return haversine_km(
            float(user_location["latitude"]),
            float(user_location["longitude"]),
            float(lat),
            float(lon),
        )
    except (KeyError, TypeError, ValueError):
        return None


def normalize_vendor_candidate(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validasi satu kandidat mentah ke kontrak ``VendorSchema``.

    Toleran terhadap kandidat Google Places yang belum memiliki ``geo``: titik
    GeoJSON dibentuk dari ``location.latitude/longitude`` (urutan
    ``[longitude, latitude]``).
    """
    payload: dict[str, Any] = {
        key: copy.deepcopy(value)
        for key, value in raw.items()
        if key not in _HEAVY_KEYS
    }
    payload.setdefault("source", "internal_db")
    if isinstance(payload.get("source"), str) and payload["source"] not in {
        "internal_db",
        "google_places",
    }:
        # Kandidat eksternal dari provider discovery selalu dinormalisasi
        # sebagai kandidat Google Places.
        payload["source"] = "google_places"

    location = payload.get("location")
    if isinstance(location, Mapping):
        location = dict(location)
        coordinates = (location.get("geo") or {}).get("coordinates")
        if not coordinates:
            lat = location.get("latitude")
            lon = location.get("longitude")
            if lat is not None and lon is not None:
                location["geo"] = {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)],
                }
        payload["location"] = location

    validated = VendorSchema.model_validate(payload)
    data = validated.model_dump(mode="json")
    distance = raw.get("distance_km")
    if distance is not None:
        try:
            data["distance_km"] = round(max(0.0, float(distance)), 3)
        except (TypeError, ValueError):
            pass
    return data


def deduplicate_candidates(
    candidates: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplikasi kandidat: ``vendor_id`` dan ``place_id`` hanya muncul sekali.

    Urutan masukan dipertahankan sehingga kandidat internal yang datang lebih
    dulu menang atas duplikat dari Google Places. Mengembalikan
    ``(unik, duplikat)``.
    """
    seen_ids: set[str] = set()
    seen_places: set[str] = set()
    unique: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []

    for candidate in candidates:
        vendor_id = str(candidate.get("id") or "")
        place_id = candidate.get("place_id")
        place_key = str(place_id) if place_id else ""
        if vendor_id in seen_ids or (place_key and place_key in seen_places):
            duplicates.append(
                {
                    "vendor_id": vendor_id,
                    "place_id": place_key or None,
                    "reason": "DUPLICATE_ID_OR_PLACE",
                }
            )
            continue
        seen_ids.add(vendor_id)
        if place_key:
            seen_places.add(place_key)
        unique.append(dict(candidate))
    return unique, duplicates


def normalize_candidates(
    raw_candidates: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalisasi + deduplikasi kandidat internal & eksternal."""
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for raw in raw_candidates:
        try:
            valid.append(normalize_vendor_candidate(raw))
        except (ValidationError, ValueError, TypeError) as exc:
            invalid.append(
                {
                    "vendor_id": str(raw.get("id") or raw.get("place_id") or "unknown"),
                    "reason": type(exc).__name__,
                }
            )
    unique, duplicates = deduplicate_candidates(valid)
    metadata = {
        "normalized_count": len(unique),
        "invalid_count": len(invalid),
        "duplicate_count": len(duplicates),
        "invalid_candidates": invalid,
        "duplicates": duplicates,
    }
    return unique, metadata


class RetrievalService:
    """Mengambil kandidat internal dan menyaring berdasarkan radius user."""

    def __init__(
        self,
        vendor_repository: Any,
        embedding_service: Optional[EmbeddingProvider] = None,
    ) -> None:
        self._vendors = vendor_repository
        self._embedder = embedding_service

    async def _vector_search(
        self, query_vector: list[float], *, keyword: Optional[str], limit: int
    ) -> list[dict[str, Any]]:
        return await self._vendors.vector_search(
            query_vector,
            keyword=keyword,
            source="internal_db",
            limit=limit,
        )

    async def _geo_search(
        self, request: Mapping[str, Any], *, keyword: Optional[str]
    ) -> list[dict[str, Any]]:
        location = request["user_location"]
        return await self._vendors.find_nearby(
            float(location["latitude"]),
            float(location["longitude"]),
            float(request.get("max_distance_km", 25.0)),
            keyword=keyword,
            limit=DEFAULT_GEO_LIMIT,
        )

    async def retrieve_internal(
        self, request: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        product = request.get("product") or {}
        keyword = product.get("keyword") or None
        location = request["user_location"]
        max_distance_km = float(request.get("max_distance_km", 25.0))
        top_k = int(request.get("top_k", 3))
        candidate_limit = max(top_k * VECTOR_LIMIT_MULTIPLIER, MIN_VECTOR_CANDIDATES)
        query_text = build_retrieval_query_text(request)

        metadata: dict[str, Any] = {
            "retrieval_mode": "vector_search",
            "query_text": query_text,
            "keyword_filter": keyword,
            "keyword_filter_relaxed": False,
            "embedding_error": None,
            "vector_search_error": None,
        }
        raw_docs: list[dict[str, Any]] = []
        vector_ok = False

        if self._embedder is not None and query_text:
            try:
                query_vector = await self._embedder.embed_query(query_text)
            except Exception as exc:  # noqa: BLE001 - fallback ke geoNear
                metadata["embedding_error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Embedding query gagal: %s", metadata["embedding_error"])
            else:
                try:
                    raw_docs = await self._vector_search(
                        query_vector, keyword=keyword, limit=candidate_limit
                    )
                    vector_ok = True
                    if not raw_docs and keyword:
                        # Filter keyword terlalu sempit: longgarkan filter,
                        # kecocokan produk tetap dinilai Model 1.
                        raw_docs = await self._vector_search(
                            query_vector, keyword=None, limit=candidate_limit
                        )
                        metadata["keyword_filter_relaxed"] = True
                except Exception as exc:  # noqa: BLE001 - fallback ke geoNear
                    metadata["vector_search_error"] = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "Vector search gagal, fallback ke geoNear: %s",
                        metadata["vector_search_error"],
                    )
        else:
            metadata["vector_search_error"] = "EMBEDDING_NOT_CONFIGURED"

        if not vector_ok:
            metadata["retrieval_mode"] = "geo_near_fallback"
            raw_docs = await self._geo_search(request, keyword=keyword)
            if not raw_docs and keyword:
                raw_docs = await self._geo_search(request, keyword=None)
                metadata["keyword_filter_relaxed"] = True

        within_radius: list[dict[str, Any]] = []
        for doc in raw_docs:
            distance = vendor_distance_km(doc, location)
            if distance is None:
                continue
            if distance > max_distance_km:
                continue
            enriched_doc = dict(doc)
            enriched_doc["distance_km"] = round(distance, 3)
            enriched_doc["source"] = doc.get("source") or "internal_db"
            within_radius.append(enriched_doc)

        metadata["raw_count"] = len(raw_docs)
        metadata["within_radius_count"] = len(within_radius)
        metadata["max_distance_km"] = max_distance_km
        return within_radius, metadata
