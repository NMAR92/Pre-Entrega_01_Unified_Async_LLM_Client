"""Cliente de Anthropic (AsyncAnthropic)."""

from collections.abc import AsyncIterator

import anthropic
from anthropic import NOT_GIVEN, AsyncAnthropic

from base import MAX_RETRIES, TIMEOUT_SECONDS, BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


class AnthropicClient(BaseLLMClient):
    provider = "anthropic"
    _sdk = anthropic

    def __init__(self, api_key: str, model: str):
        self.model = model
        self.client = AsyncAnthropic(
            api_key=api_key, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS
        )

    def _params(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        # Anthropic recibe el "system" aparte y max_tokens es obligatorio.
        # No se envía temperature: la API actual de Claude ya no la acepta.
        system = " ".join(m.content for m in messages if m.role == "system")
        return {
            "model": self.model,
            "system": system or NOT_GIVEN,
            "messages": [m.model_dump() for m in messages if m.role != "system"],
            "max_tokens": config.max_tokens,
        }

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        try:
            resp = await self.client.messages.create(**self._params(messages, config))
            text = "".join(b.text for b in resp.content if b.type == "text")
            return LLMResponse(provider=self.provider, content=text)
        except Exception as exc:
            return LLMResponse(provider=self.provider, error=self.describe_error(exc))

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            async with self.client.messages.stream(
                **self._params(messages, config)
            ) as response:
                async for text in response.text_stream:
                    yield text
        except Exception as exc:
            yield f"\n[Error: {self.describe_error(exc)}]"
