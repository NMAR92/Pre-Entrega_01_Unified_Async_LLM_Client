"""Modelos de datos (Pydantic) del cliente unificado."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Configuración de generación (se valida al crear el objeto)."""

    # None = no se envía. Los modelos nuevos de OpenAI solo aceptan el valor por
    # defecto, y la API actual de Anthropic ya no acepta `temperature`.
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int = Field(default=1000, gt=0)


class LLMResponse(BaseModel):
    """Respuesta con el mismo formato para cualquier proveedor.

    Si algo falla, `error` trae un mensaje controlado y `content` queda vacío.
    """

    provider: str
    content: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None
