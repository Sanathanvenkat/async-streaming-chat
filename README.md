# P2 — Async Streaming Chat with Pydantic

Fully typed multi-turn chat client with async streaming and Pydantic v2 validation.  
Built to mirror production patterns — same architecture as Anthropic SDK streaming.

## What this demonstrates

- **`asyncio`** — non-blocking API calls; event loop stays free during streaming
- **Async generators** — tokens yielded as they arrive, not after full response
- **Pydantic v2** — every message validated at the boundary (role, content, timestamp)
- **Multi-turn history** — conversation context threaded correctly across turns
- **Swappable provider** — one line change to go from Gemini → Claude

## Architecture

```
chat.py  (async event loop)
    │
    ▼
client.py  (async generator — yields StreamChunk per token)
    │
    ├── models.py  (Pydantic v2 — Message, ChatSession, StreamChunk)
    │
    └── Gemini API  (swap → Anthropic SDK in one line)
```

## Anthropic SDK equivalent

```python
# client.py — swap this block to go Claude:
async with anthropic.messages.stream(
    model="claude-3-5-haiku-20241022",
    messages=session.get_api_messages(),
    max_tokens=1024,
) as stream:
    async for text in stream.text_stream:
        yield StreamChunk(text=text, is_final=False, turn=turn)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your GEMINI_API_KEY
```

## Run

```bash
# Default system prompt
python chat.py

# Custom system prompt
python chat.py --system "You are a Python expert. Be concise."
```

## Demo

```
════════════════════════════════════════════════════════════
  Async Streaming Chat — P2
  Session : a3f2c1d4...
  Model   : gemini-1.5-flash  (swap → claude-3-5-haiku)
  System  : You are a helpful, concise assistant.
════════════════════════════════════════════════════════════
  Commands: /history · /session · /quit
────────────────────────────────────────────────────────────

You: What is asyncio in Python?

AI: asyncio is Python's built-in library for writing concurrent code
using the async/await syntax. Instead of blocking while waiting for
I/O operations, it lets other tasks run in the meantime...
    ↳ 843ms · turn 1

You: How does it relate to threading?

AI: Unlike threading, asyncio uses a single thread with an event loop.
Threading uses OS-level threads with real parallelism but comes with
GIL and race condition complexity. asyncio is better for I/O-bound
tasks (API calls, DB queries), threading for CPU-bound work...
    ↳ 1021ms · turn 2

You: /history
── Conversation History ──────────────────────────
  [1] You (14:32:01): What is asyncio in Python?
  [2] AI  (14:32:02): asyncio is Python's built-in library...
  [3] You (14:32:15): How does it relate to threading?
  [4] AI  (14:32:16): Unlike threading, asyncio uses a single thread...
──────────────────────────────────────────────────

You: /quit
Session ended. Total turns: 2
```

## Key concepts

| Concept | Where |
|---|---|
| `async def` + `await` | `client.py` — non-blocking API call |
| `AsyncGenerator` | `client.py` — `stream_response()` yields chunks |
| `run_in_executor` | `client.py` — wraps blocking SDK in thread pool |
| Pydantic `field_validator` | `models.py` — rejects empty content at boundary |
| `asyncio.run()` | `chat.py` — entry point for the event loop |