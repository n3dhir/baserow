import uuid
from typing import Mapping

from pydantic_ai import ModelProfile
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider

OPENCODE_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
OPENCODE_USER_AGENT = "Baserow/1.0"


class OpenCodeChatProvider(OpenAIProvider):
    """
    OpenCode Go's OpenAI-compatible Chat Completions API. Its routing needs a
    client identity and a stable session per conversation, so each provider
    instance sends its own `x-opencode-session` header.
    """

    def __init__(self, *, api_key: str) -> None:
        self._session_id = str(uuid.uuid4())
        super().__init__(base_url=OPENCODE_BASE_URL, api_key=api_key)
        self.client.organization = None
        self.client.project = None

    @property
    def name(self) -> str:
        return "opencode"

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        """
        Turn off strict tool definitions: Go's models reject them, for example
        beam-contributor answers a request carrying them with HTTP 400.

        :param model_name: The OpenCode model identifier.
        :return: The merged model profile.
        """

        return merge_profile(
            OpenAIProvider.model_profile(model_name),
            OpenAIModelProfile(openai_supports_strict_tool_definition=False),
        )

    def _create_openai_client(
        self,
        *,
        base_url: str | None,
        api_key: str | None,
        http_client,
        default_headers: Mapping[str, str] | None = None,
    ):
        headers = {
            **(default_headers or {}),
            "x-opencode-session": self._session_id,
        }
        return super()._create_openai_client(
            base_url=base_url,
            api_key=api_key,
            http_client=http_client,
            default_headers=headers,
        )
