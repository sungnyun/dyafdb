"""Concrete full-duplex agents."""
from .mock import ConversationalMockAgent
from .remote import RawFrameClientAgent

__all__ = ["ConversationalMockAgent", "RawFrameClientAgent"]
