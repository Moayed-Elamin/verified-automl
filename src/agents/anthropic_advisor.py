"""Lazy Anthropic adapter for the optional Day 19B advisory boundary.

Day 24 additions: an explicit, validated retry count handed to the SDK (the
SDK owns backoff — no custom retry loop here), a real-tokenizer pre-flight via
``messages.count_tokens``, and measured usage returned alongside the parsed
output. The SDK retries timeouts too, so the caller's true per-operation
ceiling is ``timeout x (max_retries + 1)`` plus retry waits — recorded by the
runner, never assumed to equal the raw timeout.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

from src.agents.explanations import (
    ExplanationAPIError,
    ExplanationMalformedResponseError,
    ExplanationRefusalError,
    ExplanationTimeoutError,
    GenerationResult,
)

DEFAULT_MAX_RETRIES = 2


def _validated_max_retries(max_retries: int) -> int:
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise ValueError("max_retries must be an integer between 0 and 5.")
    if max_retries < 0 or max_retries > 5:
        raise ValueError("max_retries must be an integer between 0 and 5.")
    return max_retries


class AnthropicExplanationClient:
    """Small SDK adapter with no import-time client or credential work."""

    def __init__(self, api_key: str, *, max_retries: int = DEFAULT_MAX_RETRIES) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty.")
        self._api_key = api_key
        self.max_retries = _validated_max_retries(max_retries)

    def count_tokens(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
    ) -> int:
        """Count input tokens with the real tokenizer before any generation.

        The count covers the exact system prompt and user message. Structured
        output-format overhead is not included in the endpoint's count.
        """
        import anthropic

        try:
            with anthropic.Anthropic(
                api_key=self._api_key, max_retries=self.max_retries
            ) as client:
                response = client.messages.count_tokens(
                    model=model,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
        except anthropic.APITimeoutError as exc:
            raise ExplanationTimeoutError(
                str(exc) or "Anthropic token count timed out."
            ) from exc
        except anthropic.APIError as exc:
            raise ExplanationAPIError(
                str(exc) or "Anthropic token count failed."
            ) from exc
        return int(response.input_tokens)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_format: type[BaseModel],
        model: str,
        max_tokens: int,
        timeout_seconds: float,
    ) -> GenerationResult:
        """Request one parsed response without exposing tools or workflow controls."""
        import anthropic

        try:
            with anthropic.Anthropic(
                api_key=self._api_key, max_retries=self.max_retries
            ) as client:
                response = client.messages.parse(
                    model=model,
                    max_tokens=max_tokens,
                    timeout=timeout_seconds,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    output_format=output_format,
                )
        except anthropic.APITimeoutError as exc:
            raise ExplanationTimeoutError(str(exc) or "Anthropic request timed out.") from exc
        except anthropic.APIError as exc:
            raise ExplanationAPIError(str(exc) or "Anthropic API request failed.") from exc

        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            message = getattr(details, "reason", None) or "Claude refused the request."
            raise ExplanationRefusalError(str(message))

        usage = getattr(response, "usage", None)
        for block in response.content:
            parsed = getattr(block, "parsed_output", None)
            if parsed is not None:
                return GenerationResult(parsed=parsed, usage=usage)
        raise ExplanationMalformedResponseError(
            "Anthropic returned no parsed structured explanation."
        )


def load_anthropic_client_from_environment(
    *, max_retries: int = DEFAULT_MAX_RETRIES
) -> AnthropicExplanationClient | None:
    """Load credentials and construct the real client only after explicit activation."""
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    return AnthropicExplanationClient(api_key, max_retries=max_retries)
