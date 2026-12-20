"""Conversation history tests."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_chat.conversation import Conversation, approx_tokens


class ConversationTests(unittest.TestCase):
    def test_system_prompt_pinned_and_clear_keeps_it(self):
        convo = Conversation(system="be brief")
        convo.add_user("hi")
        convo.add_assistant("hello")
        convo.clear()
        self.assertEqual(convo.messages,
                         [{"role": "system", "content": "be brief"}])

    def test_invalid_role_and_empty_content_rejected(self):
        convo = Conversation()
        with self.assertRaises(ValueError):
            convo.add("narrator", "x")
        with self.assertRaises(ValueError):
            convo.add_user("   ")

    def test_messages_property_is_a_copy(self):
        convo = Conversation()
        convo.add_user("hi")
        convo.messages[0]["content"] = "tampered"
        self.assertEqual(convo.messages[0]["content"], "hi")

    def test_message_budget_trims_oldest_keeps_system_and_latest(self):
        convo = Conversation(system="sys", max_messages=4)
        for i in range(6):
            convo.add_user(f"q{i}")
            convo.add_assistant(f"a{i}")
        contents = [m["content"] for m in convo.messages]
        self.assertEqual(len(convo), 4)
        self.assertEqual(contents[0], "sys")
        self.assertEqual(contents[-1], "a5")

    def test_token_budget_trims_but_never_the_latest_message(self):
        convo = Conversation(max_tokens=10)
        convo.add_user("x" * 400)          # ~100 tokens, alone over budget
        self.assertEqual(len(convo), 1)    # kept: it is the current question
        convo.add_assistant("short")
        contents = [m["content"] for m in convo.messages]
        self.assertNotIn("x" * 400, contents)  # now trimmable, dropped first
        self.assertEqual(contents[-1], "short")

    def test_json_round_trip_and_file_round_trip(self):
        convo = Conversation(system="sys")
        convo.add_user("مرحبا")            # non-ASCII survives ensure_ascii=False
        convo.add_assistant("أهلا")
        self.assertEqual(Conversation.from_json(convo.to_json()).messages,
                         convo.messages)
        with tempfile.TemporaryDirectory() as tmp:
            path = convo.save(Path(tmp) / "chat.json")
            self.assertEqual(Conversation.load(path).messages, convo.messages)

    def test_from_json_rejects_unknown_role(self):
        with self.assertRaises(ValueError):
            Conversation.from_json('{"messages": [{"role": "x", "content": "y"}]}')

    def test_markdown_export_and_last_reply(self):
        convo = Conversation(system="sys")
        convo.add_user("q")
        convo.add_assistant("a")
        md = convo.to_markdown()
        self.assertIn("**You:** q", md)
        self.assertIn("**Assistant:** a", md)
        self.assertEqual(convo.last_assistant_reply(), "a")
        self.assertIsNone(Conversation().last_assistant_reply())

    def test_approx_tokens_floor(self):
        self.assertEqual(approx_tokens(""), 1)
        self.assertEqual(approx_tokens("x" * 40), 10)


if __name__ == "__main__":
    unittest.main()
