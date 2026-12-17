"""Agent ekstraksi produk strict source-only (docs/04 §5.1)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

from app.schemas.product import ProductExtractionSchema, ProvenanceRecord
from app.services.quota_service import QuotaService, get_quota_service
from app.tools.product_tool import (
    DEFAULT_MAX_SOURCE_CHARS,
    build_product_extraction_messages,
)


class LLMNotConfiguredError(RuntimeError):
    """Kunci/model LLM belum dikonfigurasi."""


class LLMExtractionError(RuntimeError):
    """Kegagalan ekstraksi terstruktur LLM."""


class ProductExtractor:
    """Membungkus ``llm.with_structured_output(ProductExtractionSchema)``."""

    def __init__(
        self,
        *,
        llm: Optional[Any] = None,
        api_key: str = "",
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "google/gemini-2.5-flash",
        timeout_sec: float = 10.0,
        max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
        quota_service: Optional[QuotaService] = None,
    ) -> None:
        self.model = model
        self.timeout_sec = float(timeout_sec)
        self.max_source_chars = int(max_source_chars)
        self.quota = quota_service or get_quota_service()
        self.llm = llm
        if self.llm is None and (api_key or "").strip():
            from langchain_openai import ChatOpenAI

            self.llm = ChatOpenAI(
                model=model,
                api_key=api_key.strip(),
                base_url=base_url,
                temperature=0,
                timeout=self.timeout_sec,
                max_retries=0,
            )
        self._structured = (
            self.llm.with_structured_output(ProductExtractionSchema)
            if self.llm is not None
            else None
        )

    @property
    def configured(self) -> bool:
        return self._structured is not None

    async def extract(
        self,
        *,
        request: dict[str, Any],
        source_text: str,
        source_url: Optional[str] = None,
        request_id: Optional[str] = None,
        vendor_id: Optional[str] = None,
    ) -> ProductExtractionSchema:
        if self._structured is None:
            raise LLMNotConfiguredError("LLM untuk ekstraksi produk belum dikonfigurasi")
        vendor_id = vendor_id or (request.get("_vendor_id") if request else None)
        request_id = request_id or (request.get("_request_id") if request else None)
        messages = build_product_extraction_messages(
            request=request,
            source_text=source_text,
            source_url=source_url,
            max_chars=self.max_source_chars,
        )
        try:
            raw = await asyncio.wait_for(
                self._structured.ainvoke(messages), timeout=self.timeout_sec
            )
        except asyncio.TimeoutError as exc:
            self.quota.record(
                provider="llm_extract",
                vendor_id=vendor_id,
                request_id=request_id,
                status="timeout",
            )
            raise LLMExtractionError("PRODUCT_EXTRACTION_TIMEOUT") from exc
        except Exception as exc:  # noqa: BLE001 - error provider LLM
            self.quota.record(
                provider="llm_extract",
                vendor_id=vendor_id,
                request_id=request_id,
                status="failed",
                metadata={"reason": type(exc).__name__},
            )
            raise LLMExtractionError("PRODUCT_EXTRACTION_FAILED") from exc

        try:
            result = (
                raw
                if isinstance(raw, ProductExtractionSchema)
                else ProductExtractionSchema.model_validate(raw)
            )
        except Exception as exc:  # noqa: BLE001 - output LLM tidak sesuai schema
            self.quota.record(
                provider="llm_extract",
                vendor_id=vendor_id,
                request_id=request_id,
                status="failed",
                metadata={"reason": "invalid_structured_output"},
            )
            raise LLMExtractionError("PRODUCT_EXTRACTION_INVALID_OUTPUT") from exc

        # Provenance selalu ditetapkan kode deterministik, bukan klaim LLM.
        prior = result.provenance
        provenance = ProvenanceRecord(
            source_type="vendor_website" if source_url else "vendor_source_text",
            source_url=source_url,
            retrieved_at=datetime.now(timezone.utc),
            confidence=prior.confidence if prior else None,
            evidence_snippet=prior.evidence_snippet if prior else None,
        )
        result = result.model_copy(update={"provenance": provenance})
        self.quota.record(
            provider="llm_extract",
            vendor_id=vendor_id,
            request_id=request_id,
            status="success",
        )
        return result
