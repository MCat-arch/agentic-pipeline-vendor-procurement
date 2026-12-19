"""Dependency container yang di-inject ke node LangGraph lewat ``config``.

Node membaca dependency dengan ``get_dependencies(config)``. Pada aplikasi
nyata, ``build_default_dependencies`` membuat repository MongoDB dan service
model. Pada test, objek palsu (fake repository / fake external provider) bisa
dikirim lewat ``config={"configurable": {"deps": fake_deps}}``.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Awaitable, Callable, Optional

from langchain_core.runnables import RunnableConfig

from app.config import Settings, get_settings
from app.models.model_loader import model_loader
from app.services.curation_service import CurationService
from app.services.ranking_service import RankingService
from app.services.retrieval_service import FastEmbedQueryEmbedder

ExternalDiscoveryFn = Callable[..., Awaitable[list[dict[str, Any]]]]
EnrichmentFn = Callable[..., Awaitable[dict[str, Any]]]
SynthesisFn = Callable[..., Awaitable[dict[str, Any]]]
ReviewSummarizerFn = Callable[..., Awaitable[dict[str, str]]]


@dataclass
class GraphDependencies:
    """Kumpulan dependensi node. Semua provider eksternal bersifat opsional.

    Konvensi pemanggilan provider (keyword arguments):
    - ``discover_external(request=..., needed=..., valid_count=...)`` -> list
      kandidat mentah (13 kolom standar + metadata lokasi/source).
    - ``business_enrichment(vendor=..., request=...)`` -> dict
      ``BusinessEnrichmentSchema``.
    - ``product_enrichment(vendor=..., request=...)`` -> dict
      ``ProductExtractionSchema``.
    - ``shipping_enrichment(vendor=..., request=..., business=..., product=...)``
      -> dict ``ShippingResponseSchema``.
    - ``synthesis(payload=..., language=...)`` -> dict
      ``RecommendationExplanation``.
    - ``review_summarizer(vendors=..., language=..., request_id=...)`` -> dict
      ``vendor_id -> ringkasan review`` (keterangan deterministik bila review
      tidak tersedia atau LLM gagal).

    Provider ``None`` berarti fitur belum dikonfigurasi; node akan mengisi
    status ``unavailable``/``skipped`` yang eksplisit, bukan mengarang data.
    """

    settings: Settings
    vendor_repository: Any
    curation_repository: Any
    curation_service: CurationService
    ranking_service: RankingService
    embedding_service: Optional[Any] = None
    discover_external: Optional[ExternalDiscoveryFn] = None
    business_enrichment: Optional[EnrichmentFn] = None
    product_enrichment: Optional[EnrichmentFn] = None
    shipping_enrichment: Optional[EnrichmentFn] = None
    synthesis: Optional[SynthesisFn] = None
    review_summarizer: Optional[ReviewSummarizerFn] = None


def get_dependencies(config: Optional[RunnableConfig]) -> GraphDependencies:
    """Ambil dependency dari ``config['configurable']['deps']`` atau default."""
    if config:
        configurable = config.get("configurable") or {}
        deps = configurable.get("deps")
        if deps is not None:
            return deps
    return get_default_dependencies()


@lru_cache(maxsize=1)
def get_default_dependencies() -> GraphDependencies:
    """Dependency produksi: MongoDB aktif + artefak model + tools Tahap 04."""
    from app.agents.product_extractor import ProductExtractor
    from app.agents.review_summarizer import ReviewSummaryAgent
    from app.agents.synthesis_agent import SynthesisAgent
    from app.database.mongodb import get_database
    from app.database.repositories import (
        CurationRepository,
        EnrichmentRepository,
        ShippingRepository,
        VendorRepository,
    )
    from app.services.enrichment_service import EnrichmentService
    from app.services.quota_service import get_quota_service
    from app.services.shipping_service import ShippingService
    from app.tools.district_tool import DistrictTool
    from app.tools.places_tool import GooglePlacesClient
    from app.tools.shipping_adapter import ApiCoIdShippingAdapter
    from app.tools.website_tool import WebsiteTool

    settings = get_settings()
    # Idempoten: bila graph dipanggil di luar startup FastAPI, artefak tetap
    # dipastikan termuat sebelum service inferensi dipakai.
    model_loader.load()
    db = get_database()
    quota = get_quota_service()
    vendor_repository = VendorRepository(db)
    enrichment_repository = EnrichmentRepository(db)
    shipping_repository = ShippingRepository(db)

    places_client = GooglePlacesClient(
        api_key=settings.google_places_api_key,
        base_url=settings.google_places_base_url,
        timeout_sec=settings.places_timeout_sec,
        quota_service=quota,
    )
    website_tool = WebsiteTool(
        timeout_sec=settings.web_search_fetch_timeout_sec,
        quota_service=quota,
    )
    district_tool = DistrictTool(
        base_url=settings.nominatim_base_url,
        user_agent=settings.nominatim_user_agent,
        timeout_sec=settings.places_timeout_sec,
        cache_repository=enrichment_repository,
        mapping_path=settings.district_code_mapping_path,
        quota_service=quota,
    )

    llm_api_key = settings.effective_llm_api_key
    product_extractor = (
        ProductExtractor(
            api_key=llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout_sec=settings.llm_extraction_timeout_sec,
            quota_service=quota,
        )
        if llm_api_key
        else None
    )
    synthesis_agent = (
        SynthesisAgent(
            api_key=llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.synthesis_model or settings.llm_model,
            timeout_sec=min(
                float(settings.request_timeout_sec),
                max(15.0, settings.llm_extraction_timeout_sec * 1.5),
            ),
            quota_service=quota,
        )
        if llm_api_key
        else None
    )

    review_summarizer_agent = (
        ReviewSummaryAgent(
            api_key=llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.synthesis_model or settings.llm_model,
            timeout_sec=min(
                float(settings.request_timeout_sec),
                max(20.0, float(settings.llm_extraction_timeout_sec) * 1.5),
            ),
            quota_service=quota,
        )
        if llm_api_key
        else None
    )

    enrichment_service = EnrichmentService(
        settings=settings,
        enrichment_repository=enrichment_repository,
        vendor_repository=vendor_repository,
        places_client=places_client,
        website_tool=website_tool,
        product_extractor=product_extractor,
        district_tool=district_tool,
        quota_service=quota,
    )

    shipping_adapter = None
    if (
        settings.shipping_api_key
        and settings.shipping_provider
        and settings.shipping_provider.lower() != "none"
    ):
        shipping_adapter = ApiCoIdShippingAdapter(
            api_key=settings.shipping_api_key,
            base_url=settings.shipping_base_url,
            timeout_sec=settings.shipping_timeout_sec,
            quota_service=quota,
        )
    shipping_service = ShippingService(
        shipping_repository=shipping_repository,
        adapter=shipping_adapter,
        provider_name=settings.shipping_provider,
        district_tool=district_tool,
    )

    return GraphDependencies(
        settings=settings,
        vendor_repository=vendor_repository,
        curation_repository=CurationRepository(db),
        curation_service=CurationService(model_loader),
        ranking_service=RankingService(model_loader),
        embedding_service=FastEmbedQueryEmbedder(settings.embedding_model),
        discover_external=(
            places_client.discover_candidates if places_client.configured else None
        ),
        business_enrichment=enrichment_service.business_enrichment,
        product_enrichment=enrichment_service.product_enrichment,
        shipping_enrichment=shipping_service.shipping_enrichment,
        synthesis=synthesis_agent.synthesize if synthesis_agent else None,
        review_summarizer=(
            review_summarizer_agent.summarize if review_summarizer_agent else None
        ),
    )
