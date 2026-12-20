# Local AI Chat Client

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![License: MIT](https://img.shields.io/badge/License-MIT-green) ![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![Tests](https://img.shields.io/badge/tests-33%20passing-brightgreen)

A dependency-free Python client and CLI for chatting with a language model
running **on your own machine** through [Ollama](https://ollama.com) — no API
key, no cloud account, and your prompts never leave `localhost`.

Built by **Ammar Studio** — AI engineering student, Egypt.
[LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [GitHub](https://github.com/marbdalftah72-spec)

Original application code by **Ammar**, built on Ollama's public HTTP API.
Ollama is MIT-licensed (see `NOTICE.txt` for attribution); no upstream code
is copied.

## Why local?

- **Private by design** — prompts and replies stay on your machine.
- **Free to run** — no per-token billing, no rate limits.
- **Works offline** — once a model is pulled, no network is needed.
- **Zero dependencies** — Python 3.9+ standard library only (`urllib`).
  `requirements.txt` is intentionally empty of packages.

## Quick start

### 1. Offline demo (no Ollama, no network)

Runs anywhere — a small deterministic rule-based responder with the same
interface as the real client, clearly labelled "not an LLM":

```bash
python3 main.py --demo --prompt "hello"
python3 main.py --demo            # interactive; try: count: one two three
```

### 2. Real local model

```bash
ollama serve                      # in another terminal
ollama pull llama3.2
python3 main.py --health
python3 main.py --list-models
python3 main.py --prompt "Explain recursion in one line"
python3 main.py                   # interactive REPL
```

## Features

- **Streaming replies** — Ollama's newline-delimited JSON chunks are printed
  token by token as they arrive (`--no-stream` to wait for the full reply).
- **Model fallback chain** — `--model llama3.2 --fallback phi3 --fallback mistral`
  tries each model in order; if one is not pulled or the server hiccups, the
  next one answers and the CLI reports which models failed and why, instead
  of hiding the fallback.
- **Actionable errors** — a missing model tells you the exact
  `ollama pull <model>` command; an unreachable server tells you to run
  `ollama serve` (or use `--demo`). Typed exceptions:
  `OllamaUnavailable`, `ModelNotFound`, `OllamaAPIError` (all under
  `OllamaError`).
- **Conversation history** — pinned system prompt, automatic trimming to a
  message/token budget (oldest first; your current question is never
  dropped), JSON save/load (`--save` / `--load`, `/save` in the REPL),
  Markdown export.
- **Generation stats** — each reply carries the server's token counts and
  duration, exposed as `ChatResult.tokens_per_second`.
- **Config via environment** — `OLLAMA_HOST`, `OLLAMA_MODEL`, overridable by
  `--host` / `--model`.
- **Offline demo backend** — so the app and tests run on any machine.

Interactive commands: `/help`, `/clear`, `/history`, `/save <file>`, `/exit`.

## CLI reference

| Flag | Meaning |
|---|---|
| `--prompt TEXT` | Ask one question and exit |
| `--model NAME` | Model name (default: `$OLLAMA_MODEL` or `llama3.2`) |
| `--fallback NAME` | Fallback model if the previous one fails; repeatable |
| `--host URL` | Ollama host (default: `$OLLAMA_HOST` or `http://localhost:11434`) |
| `--system TEXT` | System prompt |
| `--temperature N` | Sampling temperature, 0.0–2.0 |
| `--demo` | Offline demo backend: no Ollama, no network |
| `--list-models` | List pulled models and exit |
| `--health` | Check the server and exit |
| `--load FILE` | Resume a saved conversation (JSON) |
| `--save FILE` | Save the conversation to FILE on exit |
| `--no-stream` | Wait for the full reply instead of streaming |

## Use it as a library

```python
from local_chat import Conversation, OllamaClient, OllamaError

client = OllamaClient.from_env()          # OLLAMA_HOST / OLLAMA_MODEL
conv = Conversation(system="Answer in one short sentence.")
conv.add_user("Explain recursion in one line.")

try:
    result = client.chat_with_fallback(
        conv.messages,
        models=["llama3.2", "phi3", "mistral"],   # tried in order
        temperature=0.7,
        on_token=lambda tok: print(tok, end="", flush=True),  # streaming
    )
    print(f"\n[model={result.model} tokens/s={result.tokens_per_second}]")
except OllamaError as e:
    print(e)   # tells you exactly what to run to fix it
```

More runnable examples in [`examples/`](examples/):

| File | What it shows |
|---|---|
| `examples/01_offline_demo.py` | Demo backend + conversation, no server needed |
| `examples/02_real_ollama.py` | Real Ollama chat, streaming, fallback chain, typed errors |
| `examples/03_save_and_resume.py` | JSON save/load + Markdown export |

## Architecture

```
main.py                  CLI: argparse, REPL, one-shot prompts
local_chat/
  client.py              OllamaClient — /api/chat, /api/generate, /api/tags,
                         NDJSON streaming, fallback chain, typed errors.
                         The HTTP transport is injectable for testing.
  conversation.py        Conversation — history, trimming, JSON/Markdown I/O
  demo_backend.py        DemoBackend — offline rule-based stand-in
examples/                Runnable library examples (see table above)
tests/                   33 unit tests, no server or network required
```

The key design choice is the injectable transport: `OllamaClient` takes a
`transport(method, url, payload, timeout)` callable, so tests feed it canned
Ollama responses (including streamed chunks, 404s, and connection failures)
and assert on the exact requests it builds. The real transport is a thin
`urllib` wrapper, additionally verified end-to-end against a local HTTP
server speaking Ollama's NDJSON protocol.

## Tests

```bash
python3 -m unittest discover -s tests -v
# Ran 33 tests ... OK
```

Coverage includes: streaming reassembly, fallback order and failure
reporting, missing-model / unreachable / malformed-response errors,
temperature validation, env-config precedence, history trimming under both
budgets, JSON round-trips (including Arabic text), and the CLI in demo mode.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot reach Ollama at http://localhost:11434` | Start the server: `ollama serve` — or try `--demo` |
| Model not found | Pull it first: `ollama pull <model>`, or add a `--fallback` |
| Wrong host/port | Set `OLLAMA_HOST` or pass `--host http://host:port` |
| Slow first reply | The model is loading into memory; later replies are faster |

## Attribution and license

- This project's code is original work by Ammar, released under the MIT
  License (see `LICENSE`).
- It talks to **Ollama** (MIT License) over its local HTTP API. Full
  attribution and the upstream license reference are in `NOTICE.txt`.
  Ollama is not bundled with this project; install it separately from the
  official Ollama site.
- Model weights you pull with Ollama carry their own licenses — check the
  model card before commercial use.
