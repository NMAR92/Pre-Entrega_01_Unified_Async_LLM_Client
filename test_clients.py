import pytest
from pydantic import ValidationError

import manager
from anthropic_client import AnthropicClient
from base import BaseLLMClient
from manager import DEFAULT_MODELS, AsyncLLMManager
from openai_client import OpenAIClient
from schemas import ChatMessage, ModelConfig


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(manager, "load_dotenv", lambda: None)
    for var in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


# Verifica que ModelConfig rechaza una temperature menor a 0 o mayor a 2.
@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_temperature_fuera_de_rango(temperature):
    with pytest.raises(ValidationError):
        ModelConfig(temperature=temperature)


# Verifica que temperature acepta None (opcional) y los valores dentro de 0 y 2.
@pytest.mark.parametrize("temperature", [None, 0, 1, 2])
def test_temperature_valida(temperature):
    assert ModelConfig(temperature=temperature).temperature == temperature


# Verifica que ModelConfig rechaza max_tokens igual a 0.
def test_max_tokens_debe_ser_positivo():
    with pytest.raises(ValidationError):
        ModelConfig(max_tokens=0)


# Verifica que ChatMessage rechaza un rol desconocido y un contenido vacío.
def test_mensaje_invalido():
    with pytest.raises(ValidationError):
        ChatMessage(role="robot", content="hola")
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="")


# Verifica que el manager devuelve el cliente según LLM_PROVIDER (tolera mayúsculas y espacios) y usa el modelo por defecto.
def test_manager_elige_proveedor_segun_env(env):
    env.setenv("OPENAI_API_KEY", "k1")
    env.setenv("ANTHROPIC_API_KEY", "k2")

    env.setenv("LLM_PROVIDER", "openai")
    assert isinstance(AsyncLLMManager.get_client(), OpenAIClient)

    env.setenv("LLM_PROVIDER", "Anthropic ")
    client = AsyncLLMManager.get_client()
    assert isinstance(client, AnthropicClient)
    assert isinstance(client, BaseLLMClient)
    assert client.model == DEFAULT_MODELS["anthropic"]


# Verifica que el manager usa el modelo definido en ANTHROPIC_MODEL en lugar del por defecto.
def test_manager_usa_modelo_del_env(env):
    env.setenv("LLM_PROVIDER", "anthropic")
    env.setenv("ANTHROPIC_API_KEY", "k")
    env.setenv("ANTHROPIC_MODEL", "otro-modelo")
    assert AsyncLLMManager.get_client().model == "otro-modelo"


# Verifica que un LLM_PROVIDER no soportado lanza ValueError.
def test_manager_proveedor_invalido(env):
    env.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="LLM_PROVIDER inválido"):
        AsyncLLMManager.get_client()


# Verifica que falta de API key del proveedor elegido lanza ValueError.
def test_manager_sin_api_key(env):
    env.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        AsyncLLMManager.get_client()
