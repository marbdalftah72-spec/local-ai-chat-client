"""Local AI Chat Client — original application code by Ammar, using Ollama (MIT)."""

from .client import (ChatResult, ModelNotFound, OllamaAPIError, OllamaClient,
                     OllamaError, OllamaUnavailable)
from .conversation import Conversation
from .demo_backend import DEMO_MODEL, DemoBackend

__all__ = [
    "ChatResult", "Conversation", "DEMO_MODEL", "DemoBackend", "ModelNotFound",
    "OllamaAPIError", "OllamaClient", "OllamaError", "OllamaUnavailable",
]
__version__ = "1.0.0"
