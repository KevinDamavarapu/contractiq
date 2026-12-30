"""Send a prompt to an LLM and get back a GeneratedAnswer."""

import logging
import time
from dataclasses import dataclass
from typing import Protocol

import anthropic
from pydantic import ValidationError

from app.core.config import Settings
from app.generation.models import GeneratedAnswer

logger = logging.getLogger(__name__)


class GenerationError(Exception):
    """The LLM did not return a usable answer."""


@dataclass
class TokenUsage:
    """Running total of the tokens the API has billed."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    """Any LLM that can answer a prompt in the GeneratedAnswer format."""

    def generate(self, system: str, user: str) -> GeneratedAnswer: ...


class ClaudeClient:
    """LLMClient that calls the Claude API with structured output."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        if client is None:
            if settings.llm_api_key is None:
                raise GenerationError("LLM_API_KEY is not set")
            client = anthropic.Anthropic(api_key=settings.llm_api_key.get_secret_value())
        self.usage = TokenUsage()
        self._client = client
        self._model = settings.llm_model_name
        self._max_tokens = settings.llm_max_tokens
        self._output_config = {
            "effort": settings.llm_effort,
            "format": {
                "type": "json_schema",
                "schema": anthropic.transform_schema(GeneratedAnswer),
            },
        }

    def generate(self, system: str, user: str) -> GeneratedAnswer:
        """Return Claude's answer; raise GenerationError if there is no complete one."""
        start = time.perf_counter()
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=self._output_config,
            )
        except anthropic.APIError as exc:
            raise GenerationError(f"Claude API request failed: {exc}") from exc

        # Count before the checks below: an unusable answer is billed too.
        self.usage.calls += 1
        self.usage.input_tokens += response.usage.input_tokens
        self.usage.output_tokens += response.usage.output_tokens

        logger.info(
            "model=%s stop_reason=%s input_tokens=%d output_tokens=%d seconds=%.2f",
            self._model,
            response.stop_reason,
            response.usage.input_tokens,
            response.usage.output_tokens,
            time.perf_counter() - start,
        )

        if response.stop_reason != "end_turn":
            raise GenerationError(f"Claude stopped early: {response.stop_reason}")

        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            return GeneratedAnswer.model_validate_json(text)
        except ValidationError as exc:
            raise GenerationError("Claude's answer did not match the schema") from exc
