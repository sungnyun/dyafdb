"""The common full-duplex agent contract.

A full-duplex speech model, by definition, *listens and speaks at the same time*.
We model that as a single synchronous tick on the 12.5 Hz Mimi clock:

    output_80ms = agent.step(heard_80ms)

On every tick the agent is handed the 80 ms of audio it "hears" (the other
model's most recent output) and must return the 80 ms it "speaks" during that
same slice of time. Because the model can both attend to the incoming frame and
emit an outgoing frame, it can interrupt, backchannel ("mhm"), pause, or talk
over the other party. These are the behaviours that separate a full-duplex
model from a turn-based one.

Every concrete model implements this one method.
The bridge knows nothing about transformers, Mimi, or websockets. It only sees
frames.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np

from .audio import ensure_frame


@dataclass
class StepOutput:
    """What an agent produces for one 80 ms tick."""

    audio: np.ndarray                      # (FRAME_SIZE,) float32, what the agent speaks now
    text: str = ""                         # any text token/delta emitted this tick (optional)
    finished: bool = False                 # True if the agent decided the conversation is over

    def __post_init__(self) -> None:
        self.audio = ensure_frame(self.audio)


class FullDuplexAgent(abc.ABC):
    """Base class for a participant in a full-duplex conversation.

    Lifecycle::

        await agent.start()
        while ...:
            out = await agent.step(heard_frame)
        await agent.aclose()

    ``step`` is declared ``async`` so that network-backed agents (Raon over a
    websocket) and compute-backed agents (PersonaPlex on a GPU, wrapped in a
    thread) share one interface. The bridge drives both participants
    concurrently each tick via ``asyncio.gather``.
    """

    #: Seconds a freshly opened session survives with no audio arriving, or None
    #: when the session waits indefinitely. Set by agents whose server reclaims
    #: idle sessions. Raon's gateway does this after about 15 s.
    #:
    #: The bridge reads this to order startup. If every agent starts at once, the
    #: first to open waits idle while the slowest one finishes priming. A long
    #: system prompt can make that wait exceed the idle timeout, and the session
    #: is closed before any audio is exchanged. Such a run ends at once with no
    #: audio, which looks like the model refusing its prompt.
    session_idle_timeout: float | None = None

    def __init__(self, name: str, speak_first: bool = False) -> None:
        self.name = name
        self.speak_first = speak_first

    async def start(self) -> None:
        """Open the session (load model / open socket / send the system prompt)."""

    @abc.abstractmethod
    async def step(self, heard: np.ndarray) -> StepOutput:
        """Consume one 80 ms input frame, produce one 80 ms output frame."""
        raise NotImplementedError

    async def reset(self) -> None:
        """Reset per-conversation state for a fresh start (re-prime prompts, clear
        streaming state). The default does nothing. Stateful in-process agents
        override this.
        Agents that get a fresh session per connection (websocket clients) need
        nothing here."""
        return None

    async def apply_config(self, *, system_prompt: str | None = None,
                           voice: str | None = None, seed: int | None = None) -> None:
        """Re-prime this agent with a new persona/voice for the coming
        conversation, without reloading model weights. The default does nothing.
        In-process model agents (PersonaPlex) override it. Called by the server
        when a client sends a CONFIG opcode on connect (see agents/remote.py)."""
        return None

    def describe(self) -> dict:
        """Describe this agent for the run record. Servers attach it to the
        READY frame and runners store it in run.json, so every run names the
        adapter (and its parameters) that produced it. Subclasses extend it
        with their config."""
        return {"agent_class": type(self).__name__}

    async def aclose(self) -> None:
        """Tear down the session."""
