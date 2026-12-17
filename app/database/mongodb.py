from typing import Optional
import certifi
from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

_client: Optional[AsyncMongoClient] = None


async def connect_mongodb() -> AsyncDatabase:
    """Initialize and return the async MongoDB database instance."""
    global _client
    settings = get_settings()
    if _client is None:
        _client = AsyncMongoClient(settings.mongodb_uri, tlsCAFile=certifi.where())
        await _client.admin.command("ping")
        logger.info("Connected to MongoDB database: %s", settings.mongodb_db_name)
    return _client[settings.mongodb_db_name]


def get_database() -> AsyncDatabase:
    """Return the active async MongoDB database instance."""
    global _client
    settings = get_settings()
    if _client is None:
        _client = AsyncMongoClient(settings.mongodb_uri, tlsCAFile=certifi.where())
    return _client[settings.mongodb_db_name]


async def close_mongodb() -> None:
    """Close the async MongoDB client on shutdown."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None
        logger.info("Closed MongoDB connection")
