"""Agent sintesis penjelasan final tanpa mengubah ranking (docs/04 §5.3)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.product_extractor import LLMNotConfiguredError
from app.schemas.response import RecommendationExplanation
from app.services.quota_service import QuotaService, get_quota_service

SYNTHESIS_SYSTEM_PROMPT = """You are a procurement recommendation explanation assistant.
Explain the pre-ranked vendor recommendations using ONLY the provided structured JSON data.

Strict rules:
1. Preserve the exact vendor ranking and order given in the input.
2. Never modify vendor ranks, ranking scores, or add/remove vendors.
3. Never invent product prices, shipping costs, stock, specifications, or business details.
4. Clearly distinguish verified data, estimated/cached data, unavailable/skipped items (such as skipped shipping), and not-found information.
5. Highlight meaningful differences across the selected vendors (distance, rating/reviews, product match, price/shipping availability).
6. Explicitly note incomplete product or shipping data in the limitations list.
7. Do not claim a vendor is legally verified or guarantees quality without explicit evidence.
8. Write the entire output in the requested language ("id" for Indonesian, "en" for English)."""


class LLMSynthesisError(RuntimeError):
    """Kegagalan sintesis penjelasan LLM."""


class SynthesisAgent:
    """Membungkus ``llm.with_structured_output(RecommendationExplanation)``."""

    def __init__(
        self,
        *,
        llm: Optional[Any] = None,
        api_key: str = "",
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "google/gemini-2.5-flash",
        timeout_sec: float = 15.0,
        quota_service: Optional[QuotaService] = None,
    ) -> None:
        self.model = model
        self.timeout_sec = float(timeout_sec)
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
            self.llm.with_structured_output(RecommendationExplanation)
            if self.llm is not None
            else None
        )

    @property
    def configured(self) -> bool:
        return self._structured is not None

    async def synthesize(
        self,
        *,
        payload: dict[str, Any],
        language: str = "id",
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if self._structured is None:
            raise LLMNotConfiguredError("LLM untuk sintesis penjelasan belum dikonfigurasi")
        if request_id is None:
            request_id = payload.get("request_id") or (payload.get("request") or {}).get(
                "_request_id"
            )
        language = "en" if language == "en" else "id"
        language_instruction = (
            "Requested output language: English (en). Write every field in English."
            if language == "en"
            else "Requested output language: Indonesian (id). Tulis seluruh field dalam Bahasa Indonesia."
        )
        human = (
            f"{language_instruction}\n\n"
            "The following JSON is READ-ONLY pre-ranked data from the system. "
            "Do not change ranks, scores, vendor order, or vendor membership. "
            "Only produce summary, vendor_explanations (in the same order as recommendations), "
            "and limitations.\n\n"
            "Structured data (JSON):\n"
            f"{json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)}"
        )
        messages = [
            SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
            HumanMessage(content=human),
        ]
        try:
            raw = await asyncio.wait_for(
                self._structured.ainvoke(messages), timeout=self.timeout_sec
            )
        except asyncio.TimeoutError as exc:
            self.quota.record(
                provider="llm_synthesis", request_id=request_id, status="timeout"
            )
            raise LLMSynthesisError("SYNTHESIS_TIMEOUT") from exc
        except Exception as exc:  # noqa: BLE001 - error provider LLM
            self.quota.record(
                provider="llm_synthesis",
                request_id=request_id,
                status="failed",
                metadata={"reason": type(exc).__name__},
            )
            raise LLMSynthesisError("SYNTHESIS_FAILED") from exc

        try:
            explanation = (
                raw
                if isinstance(raw, RecommendationExplanation)
                else RecommendationExplanation.model_validate(raw)
            )
        except Exception as exc:  # noqa: BLE001 - output tidak sesuai schema
            self.quota.record(
                provider="llm_synthesis",
                request_id=request_id,
                status="failed",
                metadata={"reason": "invalid_structured_output"},
            )
            raise LLMSynthesisError("SYNTHESIS_INVALID_OUTPUT") from exc

        self.quota.record(
            provider="llm_synthesis", request_id=request_id, status="success"
        )
        return explanation.model_dump(mode="json")
