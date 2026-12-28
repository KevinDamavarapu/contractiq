"""Check that the Claude API key, model name and settings work."""

import anthropic

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    if settings.llm_api_key is None:
        raise SystemExit("LLM_API_KEY is not set in .env")

    client = anthropic.Anthropic(api_key=settings.llm_api_key.get_secret_value())
    response = client.messages.create(
        model=settings.llm_model_name,
        max_tokens=settings.llm_max_tokens,
        output_config={"effort": settings.llm_effort},
        messages=[{"role": "user", "content": "In one sentence, what is a governing law clause?"}],
    )

    for block in response.content:
        if block.type == "text":
            print(block.text)
    print("stop_reason:", response.stop_reason)
    print("tokens in/out:", response.usage.input_tokens, response.usage.output_tokens)


if __name__ == "__main__":
    main()
