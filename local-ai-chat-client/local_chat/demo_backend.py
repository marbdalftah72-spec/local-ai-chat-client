"""Offline demo backend — original code by Ammar.

A tiny deterministic rule-based responder with the same interface as
OllamaClient.chat(). It exists so the app (and its tests) run anywhere —
no Ollama install, no model download, no network — and so the CLI can
degrade gracefully with a clear label instead of a stack trace when the
local server is down. It is NOT a language model and says so in every reply
header the CLI prints.
"""

from __future__ import annotations

import re
from typing import Callable, Optional, Sequence

from .client import ChatResult

DEMO_MODEL = "demo-offline (not an LLM)"


class DemoBackend:
    model = DEMO_MODEL

    def health(self) -> bool:
        return True

    def list_models(self) -> list:
        return [DEMO_MODEL]

    def chat(self, messages: Sequence[dict], model: Optional[str] = None,
             temperature: Optional[float] = None,
             on_token: Optional[Callable[[str], None]] = None) -> ChatResult:
        prompt = next((m["content"] for m in reversed(messages)
                       if m["role"] == "user"), "")
        reply = self._reply(prompt.strip(), turn=len(messages))
        if on_token is not None:
            for word in reply.split(" "):
                on_token(word + " ")
        return ChatResult(content=reply, model=DEMO_MODEL,
                          eval_count=len(reply.split()))

    # -- rules -------------------------------------------------------------
    def _reply(self, prompt: str, turn: int) -> str:
        lower = prompt.lower()
        if not prompt:
            return "Say something and I will respond. (Offline demo mode.)"
        if re.search(r"\b(hi|hello|hey|salam)\b", lower) or "مرحبا" in prompt:
            return ("Hello! I am the offline demo backend. Start Ollama "
                    "(`ollama serve`) and drop --demo to chat with a real local model.")
        if "help" in lower or "what can you do" in lower:
            return ("In demo mode I can: greet you, count words (`count: <text>`), "
                    "shout text back (`upper: <text>`), reverse text "
                    "(`reverse: <text>`), and report the turn number. "
                    "Everything else needs a real model via Ollama.")
        if lower.startswith("count:"):
            text = prompt.split(":", 1)[1].strip()
            return f"That is {len(text.split())} word(s) and {len(text)} character(s)."
        if lower.startswith("upper:"):
            return prompt.split(":", 1)[1].strip().upper()
        if lower.startswith("reverse:"):
            return prompt.split(":", 1)[1].strip()[::-1]
        if "turn" in lower:
            return f"This conversation currently holds {turn} message(s)."
        return (f"[demo] You said: \"{prompt}\" — connect Ollama for a real "
                f"model answer. Type `help` for what demo mode can do.")
