"""Groq API client for Stage 5 final answer synthesis ONLY."""

from __future__ import annotations

from graph_zero.config import GenerationConfig
from graph_zero.generation.prompt import (
    ABSTENTION_TEXT,
    SYSTEM_PROMPT,
    build_evidence_context,
    build_user_prompt,
    extract_citations,
)
from graph_zero.schemas import GeneratedAnswer, RetrievedChunk


class GroqGenerator:
    """Thin Groq wrapper enforcing evidence grounding and citation checks."""

    def __init__(self, api_key: str | None, cfg: GenerationConfig | None = None) -> None:
        self.api_key = api_key
        self.cfg = cfg or GenerationConfig()
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not configured. Set it in .env.")
        if self._client is None:
            from groq import Groq

            self._client = Groq(api_key=self.api_key)
        return self._client

    def generate(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        strategy: str = "",
    ) -> GeneratedAnswer:
        used_tokens = sum(r.chunk.token_count for r in retrieved)
        if not retrieved:
            return GeneratedAnswer(
                query=query,
                answer=ABSTENTION_TEXT,
                citations=[],
                invalid_citations=[],
                abstained=True,
                strategy=strategy,
                model=self.cfg.model,
                evidence_count=0,
                used_tokens=0,
            )

        context, registry = build_evidence_context(retrieved)
        user_prompt = build_user_prompt(query, context)

        client = self._get_client()
        response = client.chat.completions.create(
            model=self.cfg.model,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer_text = (response.choices[0].message.content or "").strip()
        citations, invalid = extract_citations(answer_text, registry)
        abstained = ABSTENTION_TEXT.lower() in answer_text.lower()

        return GeneratedAnswer(
            query=query,
            answer=answer_text,
            citations=citations,
            invalid_citations=invalid,
            abstained=abstained,
            strategy=strategy,
            model=self.cfg.model,
            evidence_count=len(retrieved),
            used_tokens=used_tokens,
        )
