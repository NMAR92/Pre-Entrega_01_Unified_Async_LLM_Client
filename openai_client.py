"""Cliente de OpenAI (AsyncOpenAI)."""

from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from base import MAX_RETRIES, TIMEOUT_SECONDS, BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


class OpenAIClient(BaseLLMClient):
    provider = "openai"
    _sdk = openai

    def __init__(self, api_key: str, model: str):
        self.model = model
        self.client = AsyncOpenAI(
            api_key=api_key, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS
        )

    def _params(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        params = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            # Incluye los tokens de razonamiento de los modelos nuevos.
            "max_completion_tokens": config.max_tokens,
        }
        if config.temperature is not None:
            params["temperature"] = config.temperature
        return params

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        try:
            resp = await self.client.chat.completions.create(
                **self._params(messages, config)
            )
            return LLMResponse(
                provider=self.provider, content=resp.choices[0].message.content or ""
            )
        except Exception as exc:
            return LLMResponse(provider=self.provider, error=self.describe_error(exc))

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            response = await self.client.chat.completions.create(
                **self._params(messages, config), stream=True
            )
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            yield f"\n[Error: {self.describe_error(exc)}]"
