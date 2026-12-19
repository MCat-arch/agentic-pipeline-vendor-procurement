from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def _resolve_asset_path(value: str) -> str:
    """Resolve relative asset paths against package root when CWD differs."""
    if not value:
        return value
    candidate = Path(value)
    if candidate.is_absolute() or candidate.exists():
        return value
    anchored = _PACKAGE_ROOT / candidate
    if anchored.exists():
        return str(anchored)
    return value


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "Procurement Recommender API"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"
    orchestrator_service_token: SecretStr = SecretStr("")
    enable_legacy_routes: bool = False
    expose_api_docs: bool = False

    # LLM & Embedding (OpenRouter / OpenAI-compatible + Hugging Face Inference)
    llm_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = ""
    llm_api_key: str = ""
    llm_model: str = "google/gemini-2.5-flash"
    # Opsional: model khusus sintesis penjelasan; kosong = pakai LLM_MODEL.
    synthesis_model: str = ""
    hf_token: str = ""
    embedding_provider: str = "fastembed"
    embedding_base_url: str = "https://router.huggingface.co/hf-inference"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dimensions: int = 384

    # MongoDB Atlas
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "procurement_recommender"

    # Google Places
    google_places_api_key: str = ""
    google_places_base_url: str = "https://places.googleapis.com/v1"

    # Shipping (api.co.id)
    shipping_provider: str = "api_co_id"
    shipping_base_url: str = "https://use.api.co.id"
    shipping_api_key: str = ""

    # Geocoding & district mapping
    nominatim_user_agent: str = "procurement-recommender/1.0"
    nominatim_base_url: str = "https://nominatim.openstreetmap.org"
    district_code_mapping_path: str = "data/district_code_mapping.json"

    # ML Model Artifacts
    curation_model_path: str = "models/curation/firaza_vendor_classifier.joblib"
    ranking_model_path: str = "models/ranking-cbf/vendor_cbf_artifact.joblib"

    # Concurrency & Timeouts
    request_timeout_sec: int = 30
    enrichment_concurrency_limit: int = 4
    places_timeout_sec: float = 8.0
    web_search_fetch_timeout_sec: float = 12.0
    llm_extraction_timeout_sec: float = 10.0
    shipping_timeout_sec: float = 8.0
    enrichment_total_budget_sec: float = 22.0
    enrichment_business_cache_ttl_hours: int = 168
    enrichment_product_cache_ttl_hours: int = 24

    @field_validator(
        "district_code_mapping_path",
        "curation_model_path",
        "ranking_model_path",
        mode="after",
    )
    @classmethod
    def _normalize_asset_paths(cls, value: str) -> str:
        return _resolve_asset_path(value)

    @property
    def effective_llm_api_key(self) -> str:
        """Kunci LLM dari OPENROUTER_API_KEY atau alias generik LLM_API_KEY."""
        return (self.openrouter_api_key or self.llm_api_key or "").strip()

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
