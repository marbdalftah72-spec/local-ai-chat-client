"""Conversation history: trimming, persistence, export. Original code by Ammar."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

ROLES = ("system", "user", "assistant")


def approx_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Good enough for trimming;
    the server reports exact counts in ChatResult after each reply."""
    return max(1, len(text) // 4)


class Conversation:
    """Ordered chat history with a pinned system prompt and a size budget."""

    def __init__(self, system: Optional[str] = None,
                 max_messages: int = 40, max_tokens: int = 4096) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self._messages: list = []
        if system:
            self._messages.append({"role": "system", "content": system})

    # -- mutation ----------------------------------------------------------
    def add(self, role: str, content: str) -> None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        if not content.strip():
            raise ValueError("content must not be empty")
        self._messages.append({"role": role, "content": content})
        self._trim()

    def add_user(self, content: str) -> None:
        self.add("user", content)

    def add_assistant(self, content: str) -> None:
        self.add("assistant", content)

    def clear(self) -> None:
        """Drop everything except the system prompt."""
        self._messages = [m for m in self._messages if m["role"] == "system"]

    def _trim(self) -> None:
        """Enforce the message/token budget, oldest first, system pinned.

        The most recent message is never dropped, even if it alone busts
        the token budget — truncating the user's current question would be
        worse than sending an over-budget prompt.
        """
        while len(self._messages) > 1 and (
            len(self._messages) > self.max_messages
            or self.token_estimate() > self.max_tokens
        ):
            idx = next((i for i, m in enumerate(self._messages[:-1])
                        if m["role"] != "system"), None)
            if idx is None:
                break
            del self._messages[idx]

    # -- views -------------------------------------------------------------
    @property
    def messages(self) -> list:
        return [dict(m) for m in self._messages]  # copy: callers can't mutate us

    def __len__(self) -> int:
        return len(self._messages)

    def token_estimate(self) -> int:
        return sum(approx_tokens(m["content"]) for m in self._messages)

    def last_assistant_reply(self) -> Optional[str]:
        for message in reversed(self._messages):
            if message["role"] == "assistant":
                return message["content"]
        return None

    # -- persistence -------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({"messages": self._messages}, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str, **kwargs) -> "Conversation":
        data = json.loads(text)
        messages = data["messages"] if isinstance(data, dict) else data
        convo = cls(**kwargs)
        for message in messages:
            role, content = message["role"], message["content"]
            if role not in ROLES:
                raise ValueError(f"unknown role in saved conversation: {role!r}")
            convo._messages.append({"role": role, "content": content})
        convo._trim()
        return convo

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path], **kwargs) -> "Conversation":
        return cls.from_json(Path(path).read_text(encoding="utf-8"), **kwargs)

    def to_markdown(self) -> str:
        labels = {"system": "System", "user": "You", "assistant": "Assistant"}
        lines = ["# Conversation", ""]
        for message in self._messages:
            lines += [f"**{labels[message['role']]}:** {message['content']}", ""]
        return "\n".join(lines)
