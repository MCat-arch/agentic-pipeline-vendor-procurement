"""Idempotent migration script: load cleaned vendor Excel dataset, generate vector
embeddings via Hugging Face Inference API (or OpenAI-compatible API), upsert into
MongoDB Atlas, and create GeoJSON + Vector Search indexes.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import certifi
import httpx
import openpyxl
from fastembed import TextEmbedding
from langchain_openai import OpenAIEmbeddings
from pymongo import MongoClient, ReplaceOne

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.database.indexes import (  # noqa: E402
    INDEX_SPECS,
    VENDORS,
    VECTOR_INDEX_NAME,
    vector_index_model,
)

DATASET_PATH = PROJECT_ROOT / "dataset" / "handuk_sarung_kardus_combine_clean.xlsx"
DEFAULT_HF_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_HF_BASE_URL = "https://router.huggingface.co/hf-inference"
COORDS_RE = re.compile(r"!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)")
PLACE_ID_RE = re.compile(r"!19s([^?&!]+)")


def parse_gmaps_metadata(link: str | None) -> tuple[float | None, float | None, str | None]:
    """Extract (latitude, longitude, place_id) from a Google Maps URL."""
    if not link:
        return None, None, None
    lat = lon = place_id = None
    coord_match = COORDS_RE.search(link)
    if coord_match:
        lat = float(coord_match.group(1))
        lon = float(coord_match.group(2))
    place_match = PLACE_ID_RE.search(link)
    if place_match:
        place_id = place_match.group(1)
    return lat, lon, place_id


def parse_reviews(raw_reviews: Any) -> list[dict[str, Any]]:
    """Parse review_user JSON string safely into a list of review dicts."""
    if isinstance(raw_reviews, list):
        return raw_reviews
    if not raw_reviews or not isinstance(raw_reviews, str):
        return []
    try:
        parsed = json.loads(raw_reviews)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def build_embedding_text(row: dict[str, Any], reviews: list[dict[str, Any]]) -> str:
    """Build rich semantic text for vector embedding from vendor attributes and reviews."""
    review_snippets = [
        r.get("isi_review", "").strip()
        for r in reviews[:5]
        if isinstance(r, dict) and r.get("isi_review")
    ]
    parts = [
        f"Kategori: {row.get('keyword') or ''}",
        f"Nama Toko: {row.get('nama_toko') or ''}",
        f"Tipe Toko: {row.get('tipe_toko') or ''}",
    ]
    if review_snippets:
        parts.append("Ulasan Pelanggan: " + " | ".join(review_snippets))
    return "\n".join(parts)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load rows from clean_data sheet into list of dicts."""
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb["clean_data"] if "clean_data" in wb.sheetnames else wb.active
    rows = list(ws.iter_rows(values_only=True))
    headers = [str(h).strip() for h in rows[0]]
    records: list[dict[str, Any]] = []
    for values in rows[1:]:
        if not any(values):
            continue
        records.append(dict(zip(headers, values)))
    wb.close()
    return records


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def _to_sentence_vector(item: Any) -> list[float]:
    """Normalize HF feature-extraction output (1D sentence vector or 2D token matrix)."""
    if not item:
        raise ValueError("Empty embedding item returned by Hugging Face API")
    if isinstance(item[0], (int, float)):
        return _l2_normalize([float(x) for x in item])
    # Token-level matrix [seq_len, hidden_dim] -> mean pool
    dim = len(item[0])
    pooled = [sum(tok[i] for tok in item) / len(item) for i in range(dim)]
    return _l2_normalize(pooled)


def embed_with_huggingface(
    texts: list[str],
    model_id: str,
    hf_token: str,
    base_url: str = DEFAULT_HF_BASE_URL,
    batch_size: int = 20,
) -> list[list[float]]:
    """Generate embeddings via Hugging Face Inference feature-extraction endpoint."""
    url = f"{base_url.rstrip('/')}/models/{model_id}/pipeline/feature-extraction"
    headers = {"Authorization": f"Bearer {hf_token}"}
    vectors: list[list[float]] = []

    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for attempt in range(3):
                resp = client.post(
                    url,
                    headers=headers,
                    json={"inputs": batch, "options": {"wait_for_model": True}},
                )
                if resp.status_code == 503 and attempt < 2:
                    time.sleep(5)
                    continue
                resp.raise_for_status()
                break
            data = resp.json()
            for item in data:
                vectors.append(_to_sentence_vector(item))
            print(f"  Embedded {len(vectors)}/{len(texts)}")
    return vectors


def ensure_indexes(collection, vector_dimensions: int) -> None:
    """Create standard indexes (shared specs) and Atlas Vector Search index."""
    for spec in INDEX_SPECS[VENDORS]:
        collection.create_index(spec["keys"], **spec["options"])

    vector_index_name = VECTOR_INDEX_NAME
    existing_search_indexes = list(collection.list_search_indexes(name=vector_index_name))
    if existing_search_indexes:
        print(f"Atlas Search Index '{vector_index_name}' already exists.")
        return

    try:
        model = vector_index_model(vector_dimensions)
        collection.create_search_index(model=model)
        print(f"Created Atlas Vector Search Index '{vector_index_name}' (dim={vector_dimensions}).")
    except Exception as exc:
        print(f"Note: Could not auto-create Atlas Search Index via driver ({exc}).")
        print(
            "If using Atlas UI, create index 'vendor_vector_index' on 'vendors.embedding' "
            f"with numDimensions={vector_dimensions}, similarity='cosine'."
        )


def main() -> None:
    settings = get_settings()
    records = load_dataset(DATASET_PATH)
    print(f"Loaded {len(records)} rows from {DATASET_PATH.name}")

    parsed_items: list[tuple[dict[str, Any], list[dict[str, Any]], str]] = []
    texts: list[str] = []
    for row in records:
        reviews = parse_reviews(row.get("review_user"))
        emb_text = build_embedding_text(row, reviews)
        parsed_items.append((row, reviews, emb_text))
        texts.append(emb_text)

    if settings.embedding_provider in {"fastembed", "huggingface"} or settings.hf_token:
        model_id = (
            DEFAULT_HF_MODEL
            if settings.embedding_model.startswith("openai/")
            else settings.embedding_model
        )
        print(f"Generating local ONNX embeddings via FastEmbed ({model_id})...")
        embedder = TextEmbedding(model_name=model_id)
        vectors = [vec.tolist() for vec in embedder.embed(texts, batch_size=32)]
        print(f"  Embedded {len(vectors)}/{len(texts)} (dim={len(vectors[0])})")
        used_model = model_id
    else:
        if not settings.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in .env")
        print(f"Generating embeddings via OpenAI-compatible ({settings.embedding_model})...")
        embeddings_client = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.embedding_base_url,
        )
        vectors = []
        for i in range(0, len(texts), 30):
            vectors.extend(embeddings_client.embed_documents(texts[i : i + 30]))
            print(f"  Embedded {len(vectors)}/{len(texts)}")
        used_model = settings.embedding_model

    actual_dim = len(vectors[0])
    now = datetime.now(timezone.utc)
    operations: list[ReplaceOne] = []
    missing_coords = 0

    for (row, reviews, emb_text), vector in zip(parsed_items, vectors):
        lat, lon, place_id = parse_gmaps_metadata(row.get("link_gmaps"))
        if lat is None or lon is None:
            missing_coords += 1
            location_doc = None
        else:
            location_doc = {
                "latitude": lat,
                "longitude": lon,
                "geo": {"type": "Point", "coordinates": [lon, lat]},
            }

        doc = {
            "id": str(row["id"]),
            "keyword": row.get("keyword"),
            "nama_toko": row.get("nama_toko"),
            "tipe_toko": row.get("tipe_toko"),
            "keakuratan": row.get("keakuratan"),
            "jarak": row.get("jarak"),
            "review": row.get("review"),
            "review_count": int(row["review_count"]) if row.get("review_count") is not None else None,
            "review_user": reviews,
            "jam_buka": row.get("jam_buka"),
            "website": row.get("website"),
            "telephone": str(row["telephone"]) if row.get("telephone") is not None else None,
            "link_gmaps": row.get("link_gmaps"),
            "place_id": place_id,
            "source": "internal_db",
            "location": location_doc,
            "embedding_text": emb_text,
            "embedding": vector,
            "embedding_model": used_model,
            "updated_at": now,
        }
        operations.append(ReplaceOne({"id": doc["id"]}, doc, upsert=True))

    client = MongoClient(settings.mongodb_uri, tlsCAFile=certifi.where())
    try:
        db = client[settings.mongodb_db_name]
        collection = db["vendors"]
        result = collection.bulk_write(operations, ordered=False)
        print(
            f"MongoDB upsert complete -> matched={result.matched_count}, "
            f"modified={result.modified_count}, upserted={result.upserted_count}, "
            f"missing_coords={missing_coords}"
        )
        ensure_indexes(collection, actual_dim)
        total_docs = collection.count_documents({})
        print(f"Total documents in '{settings.mongodb_db_name}.vendors': {total_docs}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
