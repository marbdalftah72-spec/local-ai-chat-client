"""Ollama HTTP client — original code by Ammar.

Talks to a locally running Ollama server (default http://localhost:11434)
using only the Python standard library. The transport is injectable, which
is what makes the whole client unit-testable without a server or a network.

Ollama itself is MIT-licensed; see NOTICE.txt. No upstream code is copied —
this module only calls Ollama's public HTTP API (/api/chat, /api/generate,
/api/tags).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"

# A transport receives (method, url, json_payload_or_None, timeout_seconds)
# and returns (http_status, iterable_of_response_lines_as_bytes).
# Raising ConnectionError / TimeoutError signals "server unreachable".
Transport = Callable[[str, str, Optional[dict], float], "tuple[int, Iterable[bytes]]"]


class OllamaError(Exception):
    """Base class for every error this client raises."""


class OllamaUnavailable(OllamaError):
    """The Ollama server could not be reached at all."""


class ModelNotFound(OllamaError):
    """The server answered, but the requested model is not pulled."""


class OllamaAPIError(OllamaError):
    """The server answered with an unexpected status or malformed body."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class ChatResult:
    content: str
    model: str
    done: bool = True
    eval_count: Optional[int] = None          # tokens generated, if reported
    prompt_eval_count: Optional[int] = None   # tokens in the prompt, if reported
    total_duration_ns: Optional[int] = None
    attempts: list = field(default_factory=list)  # models tried before this one

    @property
    def tokens_per_second(self) -> Optional[float]:
        if self.eval_count and self.total_duration_ns:
            return self.eval_count / (self.total_duration_ns / 1e9)
        return None


def urllib_transport(method: str, url: str, payload: Optional[dict],
                     timeout: float) -> "tuple[int, Iterable[bytes]]":
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:          # server answered, with an error
        return exc.code, exc.read().splitlines()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise ConnectionError(str(exc)) from exc
    return response.status, response  # iterating a response yields lines


class OllamaClient:
    """Minimal, dependency-free client for Ollama's local HTTP API."""

    def __init__(self, host: str = DEFAULT_HOST, model: str = DEFAULT_MODEL,
                 timeout: float = 120.0, transport: Optional[Transport] = None) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._transport = transport or urllib_transport

    @classmethod
    def from_env(cls, **overrides) -> "OllamaClient":
        """Build a client from OLLAMA_HOST / OLLAMA_MODEL, with overrides winning."""
        config = {
            "host": os.environ.get("OLLAMA_HOST", DEFAULT_HOST),
            "model": os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        }
        config.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**config)

    # -- low level ---------------------------------------------------------
    def _request(self, method: str, path: str,
                 payload: Optional[dict] = None) -> "tuple[int, Iterable[bytes]]":
        try:
            return self._transport(method, self.host + path, payload, self.timeout)
        except (ConnectionError, TimeoutError) as exc:
            raise OllamaUnavailable(
                f"Cannot reach Ollama at {self.host}. Is `ollama serve` running? ({exc})"
            ) from exc

    @staticmethod
    def _read_json(lines: Iterable[bytes], status: int) -> dict:
        body = b"\n".join(lines)
        try:
            parsed = json.loads(body.decode("utf-8")) if body.strip() else {}
        except (ValueError, UnicodeDecodeError) as exc:
            raise OllamaAPIError(f"Malformed JSON from server: {body[:200]!r}",
                                 status=status) from exc
        if not isinstance(parsed, dict):
            raise OllamaAPIError(f"Unexpected response shape: {parsed!r}", status=status)
        return parsed

    def _raise_for_status(self, status: int, parsed: dict, model: str) -> None:
        if status == 200:
            return
        message = str(parsed.get("error", f"HTTP {status}"))
        if status == 404 or "not found" in message.lower():
            raise ModelNotFound(
                f"Model '{model}' is not available on the server. "
                f"Pull it first: ollama pull {model}  (server said: {message})")
        raise OllamaAPIError(message, status=status)

    # -- public API --------------------------------------------------------
    def health(self) -> bool:
        """True if the server answers /api/tags; False instead of raising."""
        try:
            status, lines = self._request("GET", "/api/tags")
            self._read_json(lines, status)
            return status == 200
        except OllamaError:
            return False

    def list_models(self) -> list:
        status, lines = self._request("GET", "/api/tags")
        parsed = self._read_json(lines, status)
        self._raise_for_status(status, parsed, self.model)
        return [m["name"] for m in parsed.get("models", []) if "name" in m]

    def chat(self, messages: Sequence[dict], model: Optional[str] = None,
             temperature: Optional[float] = None,
             on_token: Optional[Callable[[str], None]] = None) -> ChatResult:
        """Send a chat history; stream tokens to on_token if given.

        Ollama streams newline-delimited JSON; each chunk carries a piece of
        the reply in message.content and the final chunk has done=true.
        """
        model = model or self.model
        payload: dict = {"model": model, "messages": list(messages),
                         "stream": on_token is not None}
        if temperature is not None:
            if not 0.0 <= temperature <= 2.0:
                raise ValueError("temperature must be between 0.0 and 2.0")
            payload["options"] = {"temperature": temperature}

        status, lines = self._request("POST", "/api/chat", payload)
        if on_token is None:
            parsed = self._read_json(lines, status)
            self._raise_for_status(status, parsed, model)
            return self._result_from(parsed, model)

        parts, final = [], {}
        for line in lines:
            if not line.strip():
                continue
            chunk = self._read_json([line], status)
            self._raise_for_status(status, chunk, model)
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                parts.append(piece)
                on_token(piece)
            if chunk.get("done"):
                final = chunk
        result = self._result_from(final, model)
        result.content = "".join(parts)
        return result

    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: Optional[float] = None) -> ChatResult:
        """Single-prompt completion via /api/generate (no history)."""
        model = model or self.model
        payload: dict = {"model": model, "prompt": prompt, "stream": False}
        if temperature is not None:
            if not 0.0 <= temperature <= 2.0:
                raise ValueError("temperature must be between 0.0 and 2.0")
            payload["options"] = {"temperature": temperature}
        status, lines = self._request("POST", "/api/generate", payload)
        parsed = self._read_json(lines, status)
        self._raise_for_status(status, parsed, model)
        result = self._result_from(parsed, model)
        result.content = parsed.get("response", "")
        return result

    def chat_with_fallback(self, messages: Sequence[dict],
                           models: Sequence[str],
                           temperature: Optional[float] = None,
                           on_token: Optional[Callable[[str], None]] = None) -> ChatResult:
        """Try each model in order until one answers.

        A missing model (not pulled) or an unreachable server moves on to the
        next candidate; the winning ChatResult records the failed attempts so
        the UI can tell the user a fallback happened instead of hiding it.
        """
        if not models:
            raise ValueError("models must contain at least one model name")
        attempts, last_error = [], None
        for candidate in models:
            try:
                result = self.chat(messages, model=candidate,
                                   temperature=temperature, on_token=on_token)
                result.attempts = attempts
                return result
            except OllamaError as exc:
                attempts.append({"model": candidate, "error": str(exc)})
                last_error = exc
        raise OllamaUnavailable(
            "All models failed: " +
            "; ".join(f"{a['model']} ({a['error']})" for a in attempts)
        ) from last_error

    @staticmethod
    def _result_from(parsed: dict, model: str) -> ChatResult:
        return ChatResult(
            content=parsed.get("message", {}).get("content", ""),
            model=parsed.get("model", model),
            done=bool(parsed.get("done", True)),
            eval_count=parsed.get("eval_count"),
            prompt_eval_count=parsed.get("prompt_eval_count"),
            total_duration_ns=parsed.get("total_duration"),
        )
