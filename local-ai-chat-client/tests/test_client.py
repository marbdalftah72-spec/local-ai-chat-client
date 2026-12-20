"""Client tests with a fake transport — no server, no network."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_chat.client import (ModelNotFound, OllamaAPIError, OllamaClient,
                               OllamaUnavailable)


def fake_transport(responses):
    """responses: list of (status, dict-or-list-of-dicts) or Exception.
    Returns (transport, calls) where calls records every request."""
    calls, queue = [], list(responses)

    def transport(method, url, payload, timeout):
        calls.append({"method": method, "url": url, "payload": payload})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item
        chunks = body if isinstance(body, list) else [body]
        return status, [json.dumps(c).encode() for c in chunks]

    return transport, calls


OK_CHAT = (200, {"model": "llama3.2", "done": True, "eval_count": 10,
                 "prompt_eval_count": 5, "total_duration": 2_000_000_000,
                 "message": {"role": "assistant", "content": "Hello there"}})
MISSING = (404, {"error": "model 'nope' not found, try pulling it first"})


class ChatTests(unittest.TestCase):
    def client(self, responses, **kw):
        transport, calls = fake_transport(responses)
        return OllamaClient(transport=transport, **kw), calls

    def test_chat_parses_reply_and_stats(self):
        client, calls = self.client([OK_CHAT])
        result = client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(result.content, "Hello there")
        self.assertEqual(result.eval_count, 10)
        self.assertEqual(result.tokens_per_second, 5.0)
        self.assertTrue(calls[0]["url"].endswith("/api/chat"))
        self.assertFalse(calls[0]["payload"]["stream"])

    def test_streaming_reassembles_ndjson_chunks(self):
        chunks = [{"message": {"content": "Hel"}, "done": False},
                  {"message": {"content": "lo"}, "done": False},
                  {"message": {"content": ""}, "done": True, "eval_count": 2}]
        client, calls = self.client([(200, chunks)])
        seen = []
        result = client.chat([{"role": "user", "content": "hi"}],
                             on_token=seen.append)
        self.assertEqual(seen, ["Hel", "lo"])
        self.assertEqual(result.content, "Hello")
        self.assertTrue(calls[0]["payload"]["stream"])

    def test_temperature_validated_and_sent(self):
        client, calls = self.client([OK_CHAT])
        client.chat([{"role": "user", "content": "hi"}], temperature=0.7)
        self.assertEqual(calls[0]["payload"]["options"], {"temperature": 0.7})
        with self.assertRaises(ValueError):
            client.chat([], temperature=3.0)

    def test_missing_model_raises_with_pull_hint(self):
        client, _ = self.client([MISSING])
        with self.assertRaises(ModelNotFound) as ctx:
            client.chat([{"role": "user", "content": "hi"}], model="nope")
        self.assertIn("ollama pull nope", str(ctx.exception))

    def test_unreachable_server_raises_unavailable(self):
        client, _ = self.client([ConnectionError("refused")])
        with self.assertRaises(OllamaUnavailable):
            client.chat([{"role": "user", "content": "hi"}])

    def test_server_error_raises_api_error_with_status(self):
        client, _ = self.client([(500, {"error": "boom"})])
        with self.assertRaises(OllamaAPIError) as ctx:
            client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.status, 500)

    def test_malformed_json_raises_api_error(self):
        client = OllamaClient(transport=lambda *a: (200, [b"not json"]))
        with self.assertRaises(OllamaAPIError):
            client.chat([{"role": "user", "content": "hi"}])


class FallbackTests(unittest.TestCase):
    def test_falls_through_to_next_model_and_records_attempt(self):
        transport, _ = fake_transport([MISSING, OK_CHAT])
        client = OllamaClient(transport=transport)
        result = client.chat_with_fallback(
            [{"role": "user", "content": "hi"}], ["nope", "llama3.2"])
        self.assertEqual(result.content, "Hello there")
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(result.attempts[0]["model"], "nope")

    def test_all_models_fail_raises_listing_each(self):
        transport, _ = fake_transport([MISSING, ConnectionError("down")])
        client = OllamaClient(transport=transport)
        with self.assertRaises(OllamaUnavailable) as ctx:
            client.chat_with_fallback([{"role": "user", "content": "hi"}],
                                      ["nope", "llama3.2"])
        self.assertIn("nope", str(ctx.exception))
        self.assertIn("llama3.2", str(ctx.exception))

    def test_empty_model_list_rejected(self):
        with self.assertRaises(ValueError):
            OllamaClient().chat_with_fallback([], [])


class MiscTests(unittest.TestCase):
    def test_list_models_and_health(self):
        transport, _ = fake_transport(
            [(200, {"models": [{"name": "llama3.2"}, {"name": "phi3"}]}),
             (200, {"models": []})])
        client = OllamaClient(transport=transport)
        self.assertEqual(client.list_models(), ["llama3.2", "phi3"])
        self.assertTrue(client.health())

    def test_health_false_when_down_not_raising(self):
        transport, _ = fake_transport([ConnectionError("refused")])
        self.assertFalse(OllamaClient(transport=transport).health())

    def test_generate_uses_response_field(self):
        transport, calls = fake_transport(
            [(200, {"response": "42", "done": True, "model": "llama3.2"})])
        result = OllamaClient(transport=transport).generate("meaning?")
        self.assertEqual(result.content, "42")
        self.assertTrue(calls[0]["url"].endswith("/api/generate"))

    def test_from_env_and_override_precedence(self):
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://box:9999",
                                          "OLLAMA_MODEL": "qwen2.5"}):
            client = OllamaClient.from_env()
            self.assertEqual((client.host, client.model),
                             ("http://box:9999", "qwen2.5"))
            self.assertEqual(OllamaClient.from_env(model="phi3").model, "phi3")
            self.assertEqual(OllamaClient.from_env(model=None).model, "qwen2.5")

    def test_host_trailing_slash_stripped(self):
        self.assertEqual(OllamaClient(host="http://x:1/").host, "http://x:1")


if __name__ == "__main__":
    unittest.main()
