"""Example 1 — offline demo backend (no Ollama, no network).

Run:  python3 examples/01_offline_demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_chat import Conversation, DemoBackend

backend = DemoBackend()
print("health:", backend.health(), "| models:", backend.list_models())

conv = Conversation(system="You are a concise assistant.")
conv.add_user("hello")
result = backend.chat(conv.messages)
print("reply:", result.content)
conv.add_assistant(result.content)
print("turns:", len(conv), "| approx tokens:", conv.token_estimate())
