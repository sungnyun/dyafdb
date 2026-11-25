"""The duplex bridge: two full-duplex models talking to each other.

The core idea
-------------
A full-duplex model is built to converse with a *human*: the human's microphone
audio streams in, and the model streams audio back, both at the same time. Here
we remove the human and splice the two models' audio paths together::

        agent A out  ──────────────►  agent B "hears"
        agent A "hears"  ◄──────────  agent B out

Each model behaves as if it were talking to a person, but it is talking to the
other model. We advance both on the shared 12.5 Hz / 80 ms Mimi clock.

The one-frame delay
-------------------
A's output for tick *t* cannot depend on B's output for the same tick *t*
(and vice versa) without a circular dependency. We resolve it with a
propagation delay. At tick *t* each model hears what the other emitted at tick
*t-1*. That single 80 ms of latency is well below human conversational
reaction time and is comparable to real acoustic or network round-trips. It
also lets us run both models' ``step`` calls **concurrently** each tick, since
their inputs are already known.

Termination
-----------
The loop stops on the first of:
  * ``max_seconds`` reached,
  * either agent returning ``finished=True``,
  * mutual silence for ``silence_timeout`` seconds (see :class:`SilenceTerminator`).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

from .agent import FullDuplexAgent, StepOutput
from .audio import FRAME_MS, FRAME_SIZE, silence_frame
from .recorder import ConversationRecorder
from .vad import SilenceTerminator


@dataclass
class BridgeResult:
    frames: int
    stop_reason: str
    transcript: list[dict]


class DuplexBridge:
    def __init__(
        self,
        agent_a: FullDuplexAgent,
        agent_b: FullDuplexAgent,
        *,
        max_seconds: float = 60.0,
        silence_timeout: float | None = 5.0,
        speech_threshold: float = 0.01,
        leader: int | None = None,
        lead_in_seconds: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        max_seconds:
            Hard cap on conversation length.
        silence_timeout:
            End once both models are silent this long. ``None`` disables it
            (run for the full ``max_seconds``).
        leader:
            Which agent opens the conversation: 0 = agent_a, 1 = agent_b, or
            None for no designated opener (both step from frame 0).
        lead_in_seconds:
            If a ``leader`` is set, run ONLY the leader for this long first
            (feeding it silence) so it speaks a clean opening. The follower
            hears that opening in order before responding. This avoids both
            models starting to speak at once.
        """
        self.a = agent_a
        self.b = agent_b
        self.max_frames = int(round(max_seconds * 1000.0 / FRAME_MS))
        self.leader = leader
        self.lead_in_frames = int(round(lead_in_seconds * 1000.0 / FRAME_MS))
        self.recorder = ConversationRecorder(agent_a.name, agent_b.name)
        self.terminator = (
            None
            if silence_timeout is None
            else SilenceTerminator(silence_timeout, speech_threshold)
        )

    async def _start_agents(self) -> None:
        """Open both sessions one after the other, those with an idle timeout last.

        If both sessions open at once and one side primes slowly, the fast
        side's session sits idle while the slow side works. A server that
        reclaims idle sessions would then close it before any audio is
        exchanged. Opening such sessions last starts their idle clock as late
        as possible.

        The order is taken from ``session_idle_timeout`` rather than from the
        model name, so the rule also holds for new agents. An agent that
        declares a timeout is opened after every agent that does not.
        """
        agents = [self.a, self.b]
        agents.sort(key=lambda ag: (getattr(ag, "session_idle_timeout", None) is not None,
                                    getattr(ag, "session_idle_timeout", None) or 0.0))
        for ag in agents:
            await ag.start()

    async def run(self) -> BridgeResult:
        await self._start_agents()

        prev_a = silence_frame()   # A's previous output (what B will hear this tick)
        prev_b = silence_frame()   # B's previous output (what A will hear this tick)
        stop_reason = "max_seconds"
        frame_period = FRAME_MS / 1000.0
        frame_idx = 0

        def emit(out_a: StepOutput, out_b: StepOutput, t: float) -> None:
            self.recorder.add(out_a.audio, out_b.audio)
            if out_a.text:
                self.recorder.add_text(t, self.a.name, out_a.text)
            if out_b.text:
                self.recorder.add_text(t, self.b.name, out_b.text)

        try:
            # Lead-in: the leader opens while the follower listens but stays
            # silent. The follower is still stepped every tick, so it hears the
            # leader's audio and builds conversational context. Its output is
            # discarded (not recorded and not fed back), so it cannot talk over
            # the opening. After the lead-in it is free to respond.
            if self.leader is not None and self.lead_in_frames > 0:
                leader_is_a = self.leader == 0
                leader_agent = self.a if leader_is_a else self.b
                follower_agent = self.b if leader_is_a else self.a
                prev_leader = silence_frame()
                for _ in range(min(self.lead_in_frames, self.max_frames)):
                    # The leader hears silence (the follower is muted).
                    # The follower hears the leader.
                    out_leader, _ = await asyncio.gather(
                        leader_agent.step(silence_frame()),
                        follower_agent.step(prev_leader),   # listening, output discarded
                    )
                    out_leader = _coerce(out_leader)
                    sil = StepOutput(audio=silence_frame())
                    out_a, out_b = (out_leader, sil) if leader_is_a else (sil, out_leader)
                    emit(out_a, out_b, frame_idx * frame_period)
                    prev_leader = out_leader.audio
                    frame_idx += 1
                prev_a, prev_b = (prev_leader, silence_frame()) if leader_is_a \
                    else (silence_frame(), prev_leader)

            # Main loop: symmetric full-duplex cross-wiring. Each agent hears the
            # other's previous frame. The follower has already heard the opening.
            while frame_idx < self.max_frames:
                out_a, out_b = await asyncio.gather(self.a.step(prev_b), self.b.step(prev_a))
                out_a = _coerce(out_a)
                out_b = _coerce(out_b)

                t = frame_idx * frame_period
                emit(out_a, out_b, t)

                if out_a.finished or out_b.finished:
                    stop_reason = f"agent_finished:{self.a.name if out_a.finished else self.b.name}"
                    break
                if self.terminator is not None and self.terminator.update(out_a.audio, out_b.audio):
                    stop_reason = "mutual_silence"
                    break

                prev_a, prev_b = out_a.audio, out_b.audio
                frame_idx += 1
        finally:
            await asyncio.gather(self.a.aclose(), self.b.aclose(), return_exceptions=True)

        return BridgeResult(
            frames=self.recorder.num_frames,
            stop_reason=stop_reason,
            transcript=self.recorder.transcript,
        )

    def save(self, prefix: str) -> dict[str, str]:
        return self.recorder.save(prefix)


def _coerce(out) -> StepOutput:
    """Allow agents to return either a StepOutput or a bare audio array."""
    if isinstance(out, StepOutput):
        return out
    if isinstance(out, np.ndarray):
        return StepOutput(audio=out)
    if out is None:
        return StepOutput(audio=np.zeros(FRAME_SIZE, dtype=np.float32))
    raise TypeError(f"agent.step must return StepOutput or np.ndarray, got {type(out)}")
