import logging
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from app.core.config import Settings
from app.generation.llm import ClaudeClient, GenerationError, TokenUsage

VALID_JSON = '{"sufficient_evidence": false, "statements": []}'


class FakeAnthropic:
    """Stands in for anthropic.Anthropic: records the request, returns a fixed response."""

    def __init__(self, text: str = VALID_JSON, stop_reason: str = "end_turn", error=None) -> None:
        self.messages = self
        self.request = None
        self._error = error
        self._response = SimpleNamespace(
            stop_reason=stop_reason,
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=text),
            ],
        )

    def create(self, **request):
        self.request = request
        if self._error is not None:
            raise self._error
        return self._response


def test_returns_parsed_answer_and_skips_thinking_blocks():
    answer = ClaudeClient(Settings(), FakeAnthropic()).generate("rules", "question")
    assert answer.sufficient_evidence is False
    assert answer.statements == []


def test_request_uses_settings_prompt_and_schema():
    fake = FakeAnthropic()
    settings = Settings(llm_model_name="some-model", llm_max_tokens=500, llm_effort="low")
    ClaudeClient(settings, fake).generate("rules", "question")
    assert fake.request["model"] == "some-model"
    assert fake.request["max_tokens"] == 500
    assert fake.request["system"] == "rules"
    assert fake.request["messages"] == [{"role": "user", "content": "question"}]
    assert fake.request["output_config"]["effort"] == "low"
    assert fake.request["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_unfinished_response_raises_with_the_reason(reason):
    client = ClaudeClient(Settings(), FakeAnthropic(stop_reason=reason))
    with pytest.raises(GenerationError, match=reason):
        client.generate("rules", "question")


def test_invalid_json_raises_generation_error():
    client = ClaudeClient(Settings(), FakeAnthropic(text='{"statements": ['))
    with pytest.raises(GenerationError, match="schema"):
        client.generate("rules", "question")


def test_api_failure_raises_generation_error():
    request = httpx2.Request("POST", "https://example.com")
    error = anthropic.APIConnectionError(request=request)
    client = ClaudeClient(Settings(), FakeAnthropic(error=error))
    with pytest.raises(GenerationError, match="request failed"):
        client.generate("rules", "question")


def test_missing_api_key_raises_generation_error():
    with pytest.raises(GenerationError, match="LLM_API_KEY"):
        ClaudeClient(Settings(llm_api_key=None))


def test_usage_adds_up_over_calls():
    client = ClaudeClient(Settings(), FakeAnthropic())
    client.generate("rules", "question")
    client.generate("rules", "question")
    assert client.usage == TokenUsage(calls=2, input_tokens=200, output_tokens=40)


def test_unfinished_response_still_counts_as_usage():
    client = ClaudeClient(Settings(), FakeAnthropic(stop_reason="max_tokens"))
    with pytest.raises(GenerationError):
        client.generate("rules", "question")
    assert client.usage == TokenUsage(calls=1, input_tokens=100, output_tokens=20)


def test_tokens_are_logged_without_the_prompt(caplog):
    caplog.set_level(logging.INFO, logger="app")
    ClaudeClient(Settings(), FakeAnthropic()).generate("rules", "SECRET question")
    assert "input_tokens=100 output_tokens=20" in caplog.text
    assert "SECRET" not in caplog.text
