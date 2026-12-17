"""Repository koleksi ``vendors`` (13 kolom standar + GeoJSON + embedding)."""

from typing import Any

from pymongo import DESCENDING

from app.database.indexes import VENDORS
from app.database.repositories.base import BaseRepository, aggregate_to_list, utcnow
from app.schemas.vendor import VendorSchema

VECTOR_INDEX_NAME = "vendor_vector_index"
DEFAULT_NUM_CANDIDATES_MULTIPLIER = 10
MIN_NUM_CANDIDATES = 100

# Field besar/teknis yang tidak perlu ikut dikirim ke lapisan aplikasi.
_HEAVY_FIELDS = {"_id": 0, "embedding": 0, "embedding_text": 0}


def build_geo_near_pipeline(
    latitude: float,
    longitude: float,
    max_distance_km: float,
    *,
    keyword: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Pipeline ``$geoNear`` untuk kandidat internal dalam radius tertentu.

    Koordinat GeoJSON selalu ``[longitude, latitude]`` dan ``maxDistance``
    dalam meter. ``distance_km`` dihitung dari ``distance_m`` hasil ``$geoNear``
    sehingga selalu relatif terhadap lokasi device user, bukan kolom ``jarak``
    statis dataset.
    """
    if max_distance_km <= 0:
        raise ValueError("max_distance_km harus > 0")
    if limit <= 0:
        raise ValueError("limit harus > 0")

    pipeline: list[dict[str, Any]] = [
        {
            "$geoNear": {
                "near": {
                    "type": "Point",
                    "coordinates": [float(longitude), float(latitude)],
                },
                "distanceField": "distance_m",
                "maxDistance": float(max_distance_km) * 1000.0,
                "spherical": True,
                "key": "location.geo",
            }
        }
    ]
    if keyword:
        pipeline.append({"$match": {"keyword": keyword}})
    pipeline.extend(
        [
            {"$limit": int(limit)},
            {
                "$addFields": {
                    "distance_km": {"$round": [{"$divide": ["$distance_m", 1000.0]}, 3]}
                }
            },
            {"$project": {**_HEAVY_FIELDS, "distance_m": 0}},
        ]
    )
    return pipeline


def build_vector_search_pipeline(
    query_vector: list[float],
    *,
    keyword: str | None = None,
    source: str | None = "internal_db",
    limit: int = 20,
    num_candidates: int | None = None,
) -> list[dict[str, Any]]:
    """Pipeline Atlas ``$vectorSearch`` pada ``vendors.embedding``.

    Filter hanya boleh memakai field yang terdaftar sebagai ``filter`` pada
    Atlas Vector Search Index (``keyword`` dan ``source``).
    """
    if not query_vector:
        raise ValueError("query_vector tidak boleh kosong")
    if limit <= 0:
        raise ValueError("limit harus > 0")

    filters: dict[str, Any] = {}
    if keyword:
        filters["keyword"] = keyword
    if source:
        filters["source"] = source

    if num_candidates is None:
        num_candidates = max(limit * DEFAULT_NUM_CANDIDATES_MULTIPLIER, MIN_NUM_CANDIDATES)
    num_candidates = max(int(num_candidates), int(limit))

    vector_stage: dict[str, Any] = {
        "index": VECTOR_INDEX_NAME,
        "path": "embedding",
        "queryVector": [float(v) for v in query_vector],
        "numCandidates": num_candidates,
        "limit": int(limit),
    }
    if filters:
        vector_stage["filter"] = filters

    return [
        {"$vectorSearch": vector_stage},
        {"$addFields": {"vector_score": {"$meta": "vectorSearchScore"}}},
        {"$project": _HEAVY_FIELDS},
    ]


class VendorRepository(BaseRepository):
    """Akses data vendor internal di koleksi ``vendors``."""

    collection_name = VENDORS

    async def get_by_id(self, vendor_id: str) -> dict[str, Any] | None:
        return await self._collection.find_one({"id": vendor_id}, {"_id": 0})

    async def get_by_place_id(self, place_id: str) -> dict[str, Any] | None:
        return await self._collection.find_one({"place_id": place_id}, {"_id": 0})

    async def list_by_keyword(
        self, keyword: str, *, limit: int = 50, source: str = "internal_db"
    ) -> list[dict[str, Any]]:
        cursor = (
            self._collection.find(
                {"keyword": keyword, "source": source},
                {"_id": 0, "embedding": 0, "embedding_text": 0},
            )
            .sort("id", DESCENDING)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def count_by_keyword(self, keyword: str, *, source: str = "internal_db") -> int:
        return await self._collection.count_documents({"keyword": keyword, "source": source})

    async def upsert_vendor(self, vendor: dict[str, Any]) -> None:
        """Simpan/replace dokumen vendor berdasarkan ``id`` (idempoten)."""
        vendor_id = vendor.get("id")
        if not vendor_id:
            raise ValueError("Dokumen vendor wajib memiliki field 'id'")
        doc = dict(vendor)
        doc.pop("_id", None)
        doc["updated_at"] = doc.get("updated_at") or utcnow()
        await self._collection.replace_one({"id": vendor_id}, doc, upsert=True)

    async def update_district(
        self,
        vendor_id: str,
        *,
        district_code: str,
        district_name: str | None = None,
        mapping_source: str | None = None,
        resolved_at: Any = None,
    ) -> bool:
        """Simpan hasil district_tool + metadata mapping ke dokumen vendor.

        Hanya dipanggil untuk kode yang sudah terverifikasi dari tabel referensi;
        service tidak boleh mengarang kode wilayah.
        """
        if not vendor_id:
            raise ValueError("vendor_id wajib diisi")
        code = str(district_code or "").strip()
        if not code:
            return False
        now = utcnow()
        updates: dict[str, Any] = {
            "location.district_code": code,
            "location.district_mapping_source": mapping_source or "nominatim",
            "location.district_resolved_at": resolved_at or now,
            "updated_at": now,
        }
        if district_name:
            updates["location.district_name"] = str(district_name).strip()
        result = await self._collection.update_one(
            {"id": vendor_id}, {"$set": updates}
        )
        return bool(result.modified_count or result.matched_count)

    async def find_nearby(
        self,
        latitude: float,
        longitude: float,
        max_distance_km: float,
        *,
        keyword: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Kandidat internal dalam radius ``max_distance_km`` dari user."""
        pipeline = build_geo_near_pipeline(
            latitude, longitude, max_distance_km, keyword=keyword, limit=limit
        )
        return await aggregate_to_list(self._collection, pipeline, limit=limit)

    async def vector_search(
        self,
        query_vector: list[float],
        *,
        keyword: str | None = None,
        source: str | None = "internal_db",
        limit: int = 20,
        num_candidates: int | None = None,
    ) -> list[dict[str, Any]]:
        """Kandidat internal lewat Atlas Vector Search (cosine similarity)."""
        pipeline = build_vector_search_pipeline(
            query_vector,
            keyword=keyword,
            source=source,
            limit=limit,
            num_candidates=num_candidates,
        )
        return await aggregate_to_list(self._collection, pipeline, limit=limit)


def vendor_doc_to_schema(doc: dict[str, Any]) -> VendorSchema:
    """Validasi dokumen MongoDB menjadi ``VendorSchema``.

    Field teknis (``_id``, ``embedding``, ``embedding_text``) diabaikan.
    Dokumen tanpa ``location`` lengkap akan memicu ``ValidationError``.
    """
    payload = {
        key: value
        for key, value in doc.items()
        if key not in {"_id", "embedding", "embedding_text", "distance_m"}
    }
    return VendorSchema.model_validate(payload)
