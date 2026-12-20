"""Example 3 — save a conversation to JSON / Markdown and resume it later.

Run:  python3 examples/03_save_and_resume.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_chat import Conversation, DemoBackend

backend = DemoBackend()
conv = Conversation(system="You are helpful.")
for prompt in ["hello", "count: one two three"]:
    conv.add_user(prompt)
    reply = backend.chat(conv.messages).content
    conv.add_assistant(reply)
    print(f"you> {prompt}\nbot> {reply}\n")

out = Path(__file__).with_name("conversation.json")
conv.save(out)
print("saved:", out)
print("\n--- Markdown export ---\n" + conv.to_markdown())

resumed = Conversation.load(out)
print("resumed turns:", len(resumed), "| last reply:", resumed.last_assistant_reply())
