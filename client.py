"""
client.py
─────────
Async streaming client using the new google-genai SDK.

Architecture note:
  Written to mirror how you'd use the Anthropic SDK —
  same async generator pattern, same session threading.
  Swap the import + api call to go Claude instantly.

  Anthropic equivalent:
    async with anthropic.messages.stream(...) as stream:
        async for text in stream.text_stream:
            yield StreamChunk(text=text, ...)
"""

import os
import time
import asyncio
from typing import AsyncGenerator

from google import genai
from google.genai import types
from dotenv import load_dotenv

from models import ChatSession, StreamChunk, Role

load_dotenv()

# ── Client setup ─────────────────────────────────────────────────────────────

_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

GEMINI_MODEL = "gemini-2.0-flash-lite"   # change to "claude-3-5-haiku" for Anthropic


# ── Streaming async generator ─────────────────────────────────────────────────

async def stream_response(
    session: ChatSession,
) -> AsyncGenerator[StreamChunk, None]:
    """
    Streams the LLM response token by token as an async generator.

    Usage:
        async for chunk in stream_response(session):
            print(chunk.text, end="", flush=True)

    Why async generator?
      - Caller gets tokens immediately as they arrive
      - No blocking — event loop stays free for other coroutines
      - Same pattern used in FastAPI streaming endpoints
    """
    turn = session.turn_count

    # Build contents list from history for the new SDK format
    contents = []
    for msg in session.history:
        role = "model" if msg.role == Role.ASSISTANT else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part(text=msg.content)]
            )
        )

    start = time.time()

    # Run blocking stream call in thread pool so we don't block the event loop
    loop = asyncio.get_event_loop()

    def _stream():
        chunks = []
        for chunk in _client.models.generate_content_stream(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=session.system,
                max_output_tokens=1024,
                temperature=0.7,
            ),
        ):
            if chunk.text:
                chunks.append(chunk.text)
        return chunks

    chunk_texts = await loop.run_in_executor(None, _stream)

    for text in chunk_texts:
        yield StreamChunk(text=text, is_final=False, turn=turn)
        await asyncio.sleep(0)   # yield control back to event loop

    # Final chunk signals end of stream
    yield StreamChunk(text="", is_final=True, turn=turn)