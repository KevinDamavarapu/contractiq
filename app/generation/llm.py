"""Send a prompt to an LLM and get back a GeneratedAnswer."""

from typing import Protocol

import anthropic
from pydantic import ValidationError

from app.core.config import Settings
from app.generation.models import GeneratedAnswer


class GenerationError(Exception):
    """The LLM did not return a usable answer."""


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

        if response.stop_reason != "end_turn":
            raise GenerationError(f"Claude stopped early: {response.stop_reason}")

        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            return GeneratedAnswer.model_validate_json(text)
        except ValidationError as exc:
            raise GenerationError("Claude's answer did not match the schema") from exc
