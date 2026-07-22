"""Lazy Anthropic adapter for the optional Day 19B advisory boundary."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

from src.agents.explanations import (
    ExplanationAPIError,
    ExplanationMalformedResponseError,
    ExplanationRefusalError,
    ExplanationTimeoutError,
)


class AnthropicExplanationClient:
    """Small SDK adapter with no import-time client or credential work."""

    def __init__(self, api_key: str) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty.")
        self._api_key = api_key

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_format: type[BaseModel],
        model: str,
        max_tokens: int,
        timeout_seconds: float,
    ) -> Any:
        """Request one parsed response without exposing tools or workflow controls."""
        import anthropic

        try:
            with anthropic.Anthropic(api_key=self._api_key) as client:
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

        for block in response.content:
            parsed = getattr(block, "parsed_output", None)
            if parsed is not None:
                return parsed
        raise ExplanationMalformedResponseError(
            "Anthropic returned no parsed structured explanation."
        )


def load_anthropic_client_from_environment() -> AnthropicExplanationClient | None:
    """Load credentials and construct the real client only after explicit activation."""
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    return AnthropicExplanationClient(api_key)
