"""Interfaz común y manejo de errores compartido por todos los proveedores."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from types import ModuleType

from schemas import ChatMessage, LLMResponse, ModelConfig

# Reintentos automáticos del SDK (red, 429, 5xx) con backoff exponencial, y timeout por pedido.
MAX_RETRIES = 3
TIMEOUT_SECONDS = 30.0


class BaseLLMClient(ABC):
    """Contrato que cumplen todos los clientes."""

    provider: str
    _sdk: ModuleType  # `openai` o `anthropic`: ambos exponen los mismos nombres de excepción

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> LLMResponse:
        """Devuelve la respuesta completa. Nunca lanza errores del proveedor."""

    @abstractmethod
    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Generador asíncrono de tokens. Ante un error emite un último mensaje controlado."""
        yield ""

    def describe_error(self, exc: Exception) -> str:
        """Traduce una excepción del SDK a un mensaje controlado."""
        sdk = self._sdk
        if isinstance(exc, sdk.AuthenticationError):
            return "API key inválida o sin permisos. Revisá tu .env."
        if isinstance(exc, sdk.RateLimitError):
            return "Límite de tasa o cuota excedido. Probá de nuevo en unos minutos."
        if isinstance(exc, sdk.APITimeoutError):
            return "La solicitud tardó demasiado (timeout)."
        if isinstance(exc, sdk.APIConnectionError):
            return "Error de red: no se pudo conectar con el proveedor."
        if isinstance(exc, sdk.NotFoundError):
            model = getattr(self, "model", "?")
            return (
                f"El modelo '{model}' no existe o tu cuenta no tiene acceso. "
                f"Revisá {self.provider.upper()}_MODEL en tu .env."
            )
        if isinstance(exc, sdk.APIStatusError):
            return f"El proveedor respondió con error HTTP {exc.status_code}."
        return f"Error inesperado ({type(exc).__name__}): {exc}"
