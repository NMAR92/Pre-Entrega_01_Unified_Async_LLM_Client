"""Validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming.

Correr:  python main.py
Cambiá LLM_PROVIDER en el .env (openai | anthropic); este archivo no cambia.
"""

import asyncio

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def main() -> None:
    try:
        client = AsyncLLMManager.get_client()
    except ValueError as exc:
        print(f"Error de configuración: {exc}")
        return

    messages = [
        ChatMessage(role="system", content="Sos un profesor de física. Respondé en dos oraciones."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(max_tokens=1000)

    print(f"Proveedor: {client.provider} | Modelo: {client.model}\n")

    print("--- Modo normal ---")
    response = await client.generate(messages, config)
    print(response.content if response.ok else f"[Error: {response.error}]")

    print("\n--- Modo streaming ---")
    async for token in client.stream(messages, config):
        print(token, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
