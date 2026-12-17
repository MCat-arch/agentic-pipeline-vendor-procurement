"""Buat seluruh koleksi & indeks MongoDB (kecuali Atlas Vector Search Index).

Jalankan dari root proyek:
    python scripts/init_mongodb_indexes.py

Skrip idempoten: aman dijalankan berulang. Setelah itu, bila belum ada,
Atlas Vector Search Index ``vendor_vector_index`` juga dicoba dibuat
(memerlukan cluster Atlas yang mendukung Search Index).
"""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.database.indexes import (  # noqa: E402
    VECTOR_INDEX_NAME,
    ensure_all_indexes,
    ensure_vendors_vector_index,
)
from app.database.mongodb import close_mongodb, connect_mongodb  # noqa: E402


async def main() -> None:
    settings = get_settings()
    db = await connect_mongodb()
    created = await ensure_all_indexes(db)
    for collection_name, index_names in created.items():
        print(f"{collection_name}: {', '.join(index_names)}")

    status = await ensure_vendors_vector_index(
        db["vendors"], settings.embedding_dimensions
    )
    print(f"Atlas Search Index '{VECTOR_INDEX_NAME}': {status}")
    await close_mongodb()


if __name__ == "__main__":
    asyncio.run(main())
