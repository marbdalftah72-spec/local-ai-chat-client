"""Demo backend + CLI tests (the CLI runs fully offline via --demo)."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main as cli
from local_chat import DemoBackend


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class DemoBackendTests(unittest.TestCase):
    def setUp(self):
        self.backend = DemoBackend()

    def ask(self, text):
        return self.backend.chat([{"role": "user", "content": text}]).content

    def test_greeting_points_at_real_ollama(self):
        self.assertIn("ollama serve", self.ask("hello"))

    def test_count_upper_reverse_rules(self):
        self.assertIn("3 word(s)", self.ask("count: one two three"))
        self.assertEqual(self.ask("upper: abc"), "ABC")
        self.assertEqual(self.ask("reverse: abc"), "cba")

    def test_unknown_prompt_is_labelled_demo(self):
        reply = self.ask("explain quantum gravity")
        self.assertIn("[demo]", reply)
        self.assertIn("not an LLM", self.backend.model)

    def test_streaming_callback_receives_reply(self):
        pieces = []
        result = self.backend.chat([{"role": "user", "content": "upper: hi"}],
                                   on_token=pieces.append)
        self.assertEqual("".join(pieces).strip(), result.content)

    def test_health_and_models(self):
        self.assertTrue(self.backend.health())
        self.assertEqual(self.backend.list_models(), [self.backend.model])


class CliTests(unittest.TestCase):
    def test_demo_one_shot_prompt(self):
        code, out, _ = run_cli(["--demo", "--prompt", "upper: local ai"])
        self.assertEqual(code, 0)
        self.assertIn("LOCAL AI", out)

    def test_demo_health_and_list_models(self):
        code, out, _ = run_cli(["--demo", "--health"])
        self.assertEqual((code, "ready" in out), (0, True))
        code, out, _ = run_cli(["--demo", "--list-models"])
        self.assertEqual(code, 0)
        self.assertIn("demo-offline", out)

    def test_save_then_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "session.json")
            code, _, _ = run_cli(["--demo", "--prompt", "hello", "--save", path])
            self.assertEqual(code, 0)
            code, out, _ = run_cli(["--demo", "--load", path,
                                    "--prompt", "how many turn messages?"])
            self.assertEqual(code, 0)
            self.assertIn("message(s)", out)

    def test_unreachable_ollama_exits_1_with_tip(self):
        # Port 1 on localhost refuses instantly; no server needed for this test.
        code, _, err = run_cli(["--host", "http://127.0.0.1:1",
                                "--prompt", "hi"])
        self.assertEqual(code, 1)
        self.assertIn("--demo", err)


if __name__ == "__main__":
    unittest.main()
