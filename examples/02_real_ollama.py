"""Example 2 — chat with a real local model via Ollama, with fallbacks.

Prereqs:  ollama serve   &&   ollama pull llama3.2
Run:      python3 examples/02_real_ollama.py
If Ollama is not running you get a clear, actionable error instead of a stack trace.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_chat import Conversation, OllamaClient, OllamaError

client = OllamaClient.from_env()  # OLLAMA_HOST / OLLAMA_MODEL, sensible defaults
conv = Conversation(system="Answer in one short sentence.")
conv.add_user("Explain recursion in one line.")

try:
    result = client.chat_with_fallback(
        conv.messages,
        models=["llama3.2", "phi3", "mistral"],  # tried in order
        temperature=0.7,
        on_token=lambda tok: print(tok, end="", flush=True),  # streaming
    )
    print(f"\n[model={result.model} tokens/s={result.tokens_per_second}]")
except OllamaError as e:
    # ModelNotFound -> exact `ollama pull ...` command
    # OllamaUnavailable -> run `ollama serve`, or use --demo
    print(e)
