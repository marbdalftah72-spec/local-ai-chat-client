#!/usr/bin/env python3
"""Local AI Chat Client — CLI entry point. Original code by Ammar.

Chat with a language model running on your own machine through Ollama
(MIT, see NOTICE.txt): no API key, no cloud, prompts never leave localhost.

Examples:
    python3 main.py --demo                      # offline demo, runs anywhere
    python3 main.py --prompt "Explain recursion in one line"
    python3 main.py --model llama3.2 --fallback phi3 --fallback mistral
    python3 main.py --list-models
    python3 main.py --health
    OLLAMA_MODEL=qwen2.5 python3 main.py        # interactive REPL

Interactive commands: /help  /clear  /history  /save <file>  /exit
"""

from __future__ import annotations

import argparse
import sys

from local_chat import Conversation, DemoBackend, OllamaClient, OllamaError

DEFAULT_SYSTEM = "You are a helpful assistant. Answer concisely."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chat with a local LLM via Ollama (or the offline demo backend).")
    parser.add_argument("--prompt", help="ask one question and exit")
    parser.add_argument("--model", help="model name (default: $OLLAMA_MODEL or llama3.2)")
    parser.add_argument("--fallback", action="append", default=[], metavar="MODEL",
                        help="fallback model if the previous one fails; repeatable")
    parser.add_argument("--host", help="Ollama host (default: $OLLAMA_HOST or http://localhost:11434)")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="system prompt")
    parser.add_argument("--temperature", type=float, default=None,
                        help="sampling temperature, 0.0-2.0")
    parser.add_argument("--demo", action="store_true",
                        help="offline demo backend: no Ollama, no network")
    parser.add_argument("--list-models", action="store_true", help="list pulled models and exit")
    parser.add_argument("--health", action="store_true", help="check the server and exit")
    parser.add_argument("--load", metavar="FILE", help="resume a saved conversation (JSON)")
    parser.add_argument("--save", metavar="FILE", help="save the conversation to FILE on exit")
    parser.add_argument("--no-stream", action="store_true", help="wait for the full reply")
    return parser


def ask(backend, convo: Conversation, models: list, temperature, stream: bool):
    """Send the history, print the reply (streaming by default), record it."""
    on_token = (lambda piece: print(piece, end="", flush=True)) if stream else None
    if models and hasattr(backend, "chat_with_fallback"):
        result = backend.chat_with_fallback(convo.messages, models,
                                            temperature=temperature, on_token=on_token)
    else:
        result = backend.chat(convo.messages, temperature=temperature, on_token=on_token)
    if stream:
        print()
    else:
        print(result.content)
    for attempt in result.attempts:
        print(f"[fallback] {attempt['model']} failed ({attempt['error']}); "
              f"answered by {result.model}", file=sys.stderr)
    convo.add_assistant(result.content)
    return result


def repl(backend, convo: Conversation, models: list, temperature, stream: bool) -> None:
    print(f"Local AI Chat — backend model: {models[0] if models else backend.model}")
    print("Type /help for commands, /exit to quit.")
    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print("/clear  forget history   /history  show history\n"
                  "/save <file>  save JSON   /exit  quit")
            continue
        if line == "/clear":
            convo.clear()
            print("[history cleared]")
            continue
        if line == "/history":
            print(convo.to_markdown())
            continue
        if line.startswith("/save "):
            print(f"[saved to {convo.save(line[6:].strip())}]")
            continue
        convo.add_user(line)
        print("Assistant: ", end="", flush=True)
        try:
            ask(backend, convo, models, temperature, stream)
        except OllamaError as exc:
            print(f"\n[error] {exc}", file=sys.stderr)
            print("Tip: start the server with `ollama serve`, pull a model with "
                  "`ollama pull llama3.2`, or rerun with --demo.", file=sys.stderr)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    backend = DemoBackend() if args.demo else OllamaClient.from_env(
        host=args.host, model=args.model)
    models = [] if args.demo else [backend.model, *args.fallback]

    if args.health:
        ok = backend.health()
        print("Ollama server: reachable" if ok and not args.demo else
              "Demo backend: ready (offline)" if ok else
              f"Ollama server: NOT reachable at {backend.host} — run `ollama serve`")
        return 0 if ok else 1
    if args.list_models:
        try:
            for name in backend.list_models():
                print(name)
        except OllamaError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 1
        return 0

    convo = (Conversation.load(args.load) if args.load
             else Conversation(system=args.system))
    stream = not args.no_stream
    try:
        if args.prompt:
            convo.add_user(args.prompt)
            ask(backend, convo, models, args.temperature, stream)
        else:
            repl(backend, convo, models, args.temperature, stream)
    except OllamaError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        print("Tip: `ollama serve` + `ollama pull llama3.2`, or use --demo.",
              file=sys.stderr)
        return 1
    if args.save:
        print(f"[conversation saved to {convo.save(args.save)}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
