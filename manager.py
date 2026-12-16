"""AsyncLLMManager: elige el cliente según LLM_PROVIDER del .env."""

import os

from dotenv import load_dotenv

from anthropic_client import AnthropicClient
from base import BaseLLMClient
from openai_client import OpenAIClient

DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5"}


class AsyncLLMManager:
    """Devuelve el cliente que corresponde al proveedor configurado."""

    @staticmethod
    def get_client(provider: str | None = None) -> BaseLLMClient:
        load_dotenv()
        provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()

        if provider not in DEFAULT_MODELS:
            raise ValueError(
                f"LLM_PROVIDER inválido: '{provider}'. Usá 'openai' o 'anthropic'."
            )

        prefix = provider.upper()
        api_key = os.getenv(f"{prefix}_API_KEY")
        if not api_key:
            raise ValueError(f"Falta {prefix}_API_KEY en el .env")
        model = os.getenv(f"{prefix}_MODEL") or DEFAULT_MODELS[provider]

        client_cls = OpenAIClient if provider == "openai" else AnthropicClient
        return client_cls(api_key=api_key, model=model)
