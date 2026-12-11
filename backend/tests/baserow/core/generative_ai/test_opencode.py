import json
from unittest.mock import patch

import httpx2
import pytest

from baserow.core.generative_ai.generative_ai_model_types import (
    OpenCodeGenerativeAIModelType,
)

AMBIENT_PROVIDER_ENVIRONMENT = {
    "OPENAI_API_KEY": "environment-openai-key",
    "OPENAI_BASE_URL": "https://openai.example.com/v1",
}


@pytest.fixture
def ambient_provider_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in AMBIENT_PROVIDER_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)


def _chat_completion(text: str) -> dict:
    return {
        "id": "resp-opencode",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "kimi-k3",
        "output": [
            {
                "type": "message",
                "id": "msg-opencode",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


@pytest.mark.django_db
def test_opencode_ignores_environment_credentials(
    ambient_provider_environment: None,
) -> None:
    model_type = OpenCodeGenerativeAIModelType()

    assert model_type.get_api_key() is None
    assert model_type.get_enabled_models() == []

    with (
        patch("baserow.core.generative_ai.opencode.OpenCodeChatProvider") as provider,
        pytest.raises(ValueError, match="An OpenCode API key is required."),
    ):
        model_type.get_ai_model(
            "kimi-k3", settings_override={"api_key": "", "models": ["kimi-k3"]}
        )
    provider.assert_not_called()


def test_opencode_client_targets_go_endpoint_with_session_headers() -> None:
    model = OpenCodeGenerativeAIModelType().get_ai_model(
        "kimi-k3", settings_override={"api_key": "opencode-key"}
    )
    client = model.provider.client

    assert client.api_key == "opencode-key"
    assert str(client.base_url) == "https://opencode.ai/inference/go/openai/v1/"
    assert client.organization is None
    assert client.project is None
    assert client.default_headers["x-opencode-session"]


def test_opencode_models_do_not_use_strict_tool_definitions() -> None:
    model = OpenCodeGenerativeAIModelType().get_ai_model(
        "beam-contributor", settings_override={"api_key": "opencode-key"}
    )

    assert model.profile["openai_supports_strict_tool_definition"] is False


def test_opencode_session_is_stable_per_model_and_differs_between_models() -> None:
    model_type = OpenCodeGenerativeAIModelType()
    settings_override = {"api_key": "opencode-key"}

    first = model_type.get_ai_model("kimi-k3", settings_override=settings_override)
    second = model_type.get_ai_model("kimi-k3", settings_override=settings_override)

    first_session = first.provider.client.default_headers["x-opencode-session"]
    assert first_session == first.provider.client.default_headers["x-opencode-session"]
    assert first_session != second.provider.client.default_headers["x-opencode-session"]


def test_opencode_prompt_sends_session_header_to_opencode(
    ambient_provider_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx2.Request] = []

    async def send(
        transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_chat_completion("Hello from OpenCode."))

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    model_type = OpenCodeGenerativeAIModelType()
    settings_override = {"api_key": "opencode-key", "models": ["kimi-k3"]}

    output = model_type.prompt(
        "kimi-k3",
        "Say hello.",
        temperature=0.5,
        settings_override=settings_override,
    )

    assert output == "Hello from OpenCode."
    [request] = requests
    assert request.method == "POST"
    assert str(request.url) == (
        "https://opencode.ai/inference/go/openai/v1/responses"
    )
    assert request.headers["Authorization"] == "Bearer opencode-key"
    assert request.headers["User-Agent"] == "Baserow/1.0"
    assert request.headers["x-opencode-session"]
    assert "OpenAI-Organization" not in request.headers
    body = json.loads(request.content)
    assert body["model"] == "kimi-k3"
    assert body["temperature"] == 0.5


@pytest.mark.asyncio
async def test_opencode_model_owns_and_closes_its_http_client() -> None:
    model = OpenCodeGenerativeAIModelType().get_ai_model(
        "kimi-k3", settings_override={"api_key": "opencode-key"}
    )
    provider = model.provider
    client = provider.client

    assert provider._own_http_client is client._client
    async with model:
        assert not client.is_closed()
    assert client.is_closed()
