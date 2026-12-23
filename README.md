# Unified Async LLM Client

Cliente asíncrono de LLM con una interfaz común para **OpenAI** y **Anthropic**. Permite generar respuestas completas o en streaming, valida la entrada con Pydantic y maneja los errores del proveedor sin cortar el programa.

## Características

- **Intercambiable:** `AsyncLLMManager` devuelve el cliente según `LLM_PROVIDER`; el código que lo usa no cambia.
- **Asíncrono:** usa `AsyncOpenAI` y `AsyncAnthropic` (`await` en todas las llamadas).
- **Streaming:** `stream()` es un generador asíncrono que entrega los tokens a medida que llegan.
- **Validación:** `ChatMessage` y `ModelConfig` (Pydantic). `temperature` entre 0 y 2, `max_tokens` mayor que 0.
- **Errores controlados:** red, rate limit, API key inválida y timeout devuelven un mensaje legible. Los SDK reintentan automáticamente con backoff (3 reintentos, timeout de 30 s).

## Estructura

| Archivo | Contenido |
|---|---|
| `schemas.py` | `ChatMessage`, `ModelConfig`, `LLMResponse` |
| `base.py` | `BaseLLMClient` (clase abstracta) y traducción de errores |
| `openai_client.py` | `OpenAIClient` |
| `anthropic_client.py` | `AnthropicClient` |
| `manager.py` | `AsyncLLMManager` |
| `main.py` | Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming |

## Instalación

Requiere **Python 3.12**.

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Configuración

Copia `.env.example` a `.env` y completa tus claves:

```bash
cp .env.example .env      # en Windows: copy .env.example .env
```

| Variable | Descripción | Valor por defecto |
|---|---|---|
| `LLM_PROVIDER` | Proveedor activo: `openai` o `anthropic` (cualquier otro valor da error) | — (obligatoria) |
| `OPENAI_API_KEY` | API key de OpenAI (si usas `openai`) | — |
| `OPENAI_MODEL` | Modelo de OpenAI | `gpt-4o-mini` |
| `ANTHROPIC_API_KEY` | API key de Anthropic (si usas `anthropic`) | — |
| `ANTHROPIC_MODEL` | Modelo de Anthropic | `claude-haiku-5-5` |

Solo hace falta la API key del proveedor que elijas. El archivo `.env` está en `.gitignore`: no lo subas al repositorio.

## Ejecución

```bash
python main.py
```

Imprime el proveedor y el modelo en uso, luego la respuesta en modo normal y después la misma pregunta en streaming. Para cambiar de proveedor, edita `LLM_PROVIDER` en el `.env`; `main.py` no cambia.

## Uso desde código

```python
import asyncio
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

async def run():
    client = AsyncLLMManager.get_client()  # lee LLM_PROVIDER del .env
    messages = [ChatMessage(role="user", content="Hola")]
    config = ModelConfig(max_tokens=500)

    response = await client.generate(messages, config)
    print(response.content if response.ok else response.error)

    async for token in client.stream(messages, config):
        print(token, end="", flush=True)

asyncio.run(run())
```

## Manejo de errores

- `generate()` nunca lanza errores del proveedor: devuelve un `LLMResponse` con `error` y `content` vacío (`response.ok` es `False`).
- `stream()` emite al final un mensaje `[Error: ...]` en lugar de lanzar la excepción.
- Errores de configuración (proveedor inválido o falta de API key) los lanza `AsyncLLMManager.get_client()` como `ValueError`; `main.py` los captura e imprime.

## Notas

- `temperature` es opcional a propósito (`None` por defecto y no se envía). Hacerla obligatoria rompería proveedores reales: algunos modelos nuevos de OpenAI solo aceptan el valor por defecto y la API actual de Anthropic rechaza ese parámetro. Cuando se informa, siempre se valida entre 0 y 2 (`ModelConfig` lanza `ValidationError` fuera de ese rango).
