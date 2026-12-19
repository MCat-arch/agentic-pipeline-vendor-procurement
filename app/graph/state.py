"""Definisi state LangGraph untuk workflow rekomendasi pengadaan.

State hanya menyimpan data operasional antar-node dan ringkasan; HTML mentah
atau payload besar tidak boleh disimpan di sini (docs/03 §1).
"""

from typing import Any, TypedDict


class ProcurementState(TypedDict, total=False):
    # Request & tracking
    request_id: str
    request: dict[str, Any]

    # Retrieval & Discovery
    internal_candidates: list[dict[str, Any]]
    external_candidates: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    fallback_executed: bool
    retrieval_metadata: dict[str, Any]

    # Curation (Model 1)
    curated_vendors: list[dict[str, Any]]
    valid_vendors: list[dict[str, Any]]
    curation_metadata: dict[str, Any]

    # Ranking (Model 2) - dikunci di freeze_recommendations
    ranked_vendors: list[dict[str, Any]]
    selected_vendors: list[dict[str, Any]]
    ranking_metadata: dict[str, Any]

    # Enrichment (Stage A: Business + Product, Stage B: Shipping)
    business_enrichment_results: dict[str, dict[str, Any]]
    product_enrichment_results: dict[str, dict[str, Any]]
    shipping_results: dict[str, dict[str, Any]]
    enrichment_metadata: dict[str, Any]

    # Output & Observability
    explanation: dict[str, Any]
    review_summaries: dict[str, str]
    final_response: dict[str, Any]
    errors: list[dict[str, Any]]
    execution_trace: list[dict[str, Any]]

    # Additive: asal explanation ("llm" / "deterministic_fallback") untuk status.
    synthesis_metadata: dict[str, Any]
