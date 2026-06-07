"""
models.py
─────────
Pydantic v2 models for the entire chat system.

Why Pydantic here?
  In production, LLM inputs/outputs must be validated — wrong role, empty
  content, or bad metadata can silently corrupt a conversation. Pydantic
  catches this at the boundary, not 10 calls later.
"""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class Role(str, Enum):
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"


class Message(BaseModel):
    """A single message in the conversation."""
    role:       Role
    content:    str
    timestamp:  datetime = Field(default_factory=datetime.utcnow)

    @field_validator("content")
    @classmethod
    def content_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message content cannot be empty")
        return v.strip()

    def to_api_dict(self) -> dict:
        """Converts to the format Gemini / Anthropic API expects."""
        return {"role": self.role.value, "content": self.content}


class ChatSession(BaseModel):
    """
    Holds the full conversation history for one session.
    Pydantic ensures every message added is valid before it enters history.
    """
    session_id:   str
    system:       str = "You are a helpful, concise assistant."
    history:      list[Message] = Field(default_factory=list)
    created_at:   datetime = Field(default_factory=datetime.utcnow)
    total_tokens: int = 0

    def add_message(self, role: Role, content: str) -> Message:
        """Validates and appends a message to history."""
        msg = Message(role=role, content=content)
        self.history.append(msg)
        return msg

    def get_api_messages(self) -> list[dict]:
        """Returns history in API format (excludes system message)."""
        return [m.to_api_dict() for m in self.history]

    @property
    def turn_count(self) -> int:
        return sum(1 for m in self.history if m.role == Role.USER)


class StreamChunk(BaseModel):
    """Represents one streamed token chunk from the LLM."""
    text:       str
    is_final:   bool = False
    turn:       int  = 0

    @field_validator("text")
    @classmethod
    def allow_empty_on_final(cls, v: str, info) -> str:
        # Final chunk can be empty — it's just the signal that streaming ended
        return v


class ChatResponse(BaseModel):
    """The complete assembled response after streaming finishes."""
    content:      str
    turn:         int
    duration_ms:  float
    session_id:   str