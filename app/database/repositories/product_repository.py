"""Repository katalog produk per vendor (``vendor_products``)."""

from typing import Any

from pymongo import DESCENDING

from app.database.indexes import VENDOR_PRODUCTS
from app.database.repositories.base import BaseRepository, utcnow


class ProductRepository(BaseRepository):
    """Menyimpan katalog produk internal yang terverifikasi.

    Satu dokumen = satu produk pada ``(vendor_id, category)``. Identitas produk
    memakai ``product_id`` bila ada, jika tidak memakai ``name`` (wajib salah
    satu). ``unit_price`` disimpan apa adanya beserta ``retrieved_at`` agar
    harga lama tidak pernah disajikan sebagai harga real-time.
    """

    collection_name = VENDOR_PRODUCTS

    @staticmethod
    def _identity(product: dict[str, Any]) -> str:
        product_id = product.get("product_id")
        name = product.get("name")
        if product_id:
            return f"id:{product_id}"
        if name:
            return f"name:{name}"
        raise ValueError("Produk wajib memiliki 'product_id' atau 'name'")

    async def upsert_product(
        self, vendor_id: str, category: str, product: dict[str, Any]
    ) -> dict[str, Any]:
        now = utcnow()
        identity = self._identity(product)
        doc = dict(product)
        doc.pop("_id", None)
        doc.update(
            {
                "vendor_id": vendor_id,
                "category": category,
                "product_key": identity,
                "updated_at": now,
            }
        )
        if "retrieved_at" not in doc:
            doc["retrieved_at"] = now
        await self._collection.replace_one(
            {"vendor_id": vendor_id, "category": category, "product_key": identity},
            doc,
            upsert=True,
        )
        return doc

    async def list_products(
        self, vendor_id: str, category: str, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        cursor = (
            self._collection.find(
                {"vendor_id": vendor_id, "category": category}, {"_id": 0}
            )
            .sort("updated_at", DESCENDING)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def find_product(
        self, vendor_id: str, category: str, *, name: str | None = None,
        product_id: str | None = None,
    ) -> dict[str, Any] | None:
        if product_id:
            query = {"vendor_id": vendor_id, "category": category, "product_key": f"id:{product_id}"}
        elif name:
            query = {"vendor_id": vendor_id, "category": category, "product_key": f"name:{name}"}
        else:
            raise ValueError("Sebutkan 'name' atau 'product_id'")
        return await self._collection.find_one(query, {"_id": 0})

    async def delete_products(self, vendor_id: str, category: str) -> int:
        result = await self._collection.delete_many(
            {"vendor_id": vendor_id, "category": category}
        )
        return int(result.deleted_count)
