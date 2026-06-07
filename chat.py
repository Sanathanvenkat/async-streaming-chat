"""
chat.py
───────
Multi-turn async chat client with streaming output.

Run:
    python chat.py
    python chat.py --system "You are a Python expert. Be concise."

Commands during chat:
    /history  — show full conversation so far
    /session  — show session metadata
    /quit     — exit
"""

import asyncio
import argparse
import uuid
from datetime import datetime

from models import ChatSession, Role
from client import stream_response


# ── Display helpers ───────────────────────────────────────────────────────────

def print_header(session: ChatSession) -> None:
    print("\n" + "═" * 60)
    print("  Async Streaming Chat — P2")
    print(f"  Session : {session.session_id[:8]}...")
    print(f"  Model   : gemini-2.0-flash-lite  (swap → claude-3-5-haiku)")
    print(f"  System  : {session.system[:50]}")
    print("═" * 60)
    print("  Commands: /history · /session · /quit")
    print("─" * 60 + "\n")


def print_history(session: ChatSession) -> None:
    print("\n── Conversation History ──────────────────────────")
    for i, msg in enumerate(session.history, 1):
        role_label = "You" if msg.role == Role.USER else "AI "
        ts = msg.timestamp.strftime("%H:%M:%S")
        print(f"  [{i}] {role_label} ({ts}): {msg.content[:80]}{'...' if len(msg.content) > 80 else ''}")
    print("─" * 50 + "\n")


def print_session(session: ChatSession) -> None:
    print("\n── Session Info ──────────────────────────────────")
    print(f"  ID         : {session.session_id}")
    print(f"  Created    : {session.created_at.strftime('%H:%M:%S')}")
    print(f"  Turns      : {session.turn_count}")
    print(f"  Messages   : {len(session.history)}")
    print("─" * 50 + "\n")


# ── Core async chat loop ──────────────────────────────────────────────────────

async def chat_loop(system_prompt: str) -> None:
    session = ChatSession(
        session_id=str(uuid.uuid4()),
        system=system_prompt,
    )

    print_header(session)

    while True:
        try:
            # Async input — run in executor so it doesn't block event loop
            loop = asyncio.get_event_loop()
            user_input = await loop.run_in_executor(
                None, lambda: input("You: ").strip()
            )
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        # ── Handle commands ───────────────────────────────────────────────
        if not user_input:
            continue
        if user_input == "/quit":
            print(f"\nSession ended. Total turns: {session.turn_count}")
            break
        if user_input == "/history":
            print_history(session)
            continue
        if user_input == "/session":
            print_session(session)
            continue

        # ── Add user message to session (Pydantic validates here) ─────────
        try:
            session.add_message(Role.USER, user_input)
        except ValueError as e:
            print(f"  ⚠️  Invalid input: {e}\n")
            session.history.pop()   # remove failed message
            continue

        # ── Stream assistant response ─────────────────────────────────────
        print("\nAI: ", end="", flush=True)

        full_response = ""
        start_time    = asyncio.get_event_loop().time()

        async for chunk in stream_response(session):
            if chunk.is_final:
                break
            print(chunk.text, end="", flush=True)
            full_response += chunk.text

        duration_ms = (asyncio.get_event_loop().time() - start_time) * 1000

        print(f"\n    ↳ {duration_ms:.0f}ms · turn {session.turn_count}\n")

        # ── Add validated assistant response to history ───────────────────
        if full_response.strip():
            session.add_message(Role.ASSISTANT, full_response)
        else:
            print("  ⚠️  Empty response from model, skipping history update.\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Async Streaming Multi-Turn Chat")
    parser.add_argument(
        "--system",
        default="You are a helpful, concise assistant.",
        help="System prompt for the session",
    )
    args = parser.parse_args()
    asyncio.run(chat_loop(args.system))


if __name__ == "__main__":
    main()