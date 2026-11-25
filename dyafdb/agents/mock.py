"""Mock full-duplex agents with no model and no GPU, in pure numpy.

They let the whole bridge (clock, cross-wiring, recording, VAD-based
termination) be tested end to end without downloading model weights. They also
show the contract a real adapter must satisfy: return one 80 ms frame per
``step``.

``ConversationalMockAgent`` loosely imitates full-duplex turn-taking. It speaks
in bursts, falls silent to "listen", emits a short backchannel when it hears the
other party talk during its silence, and eventually winds down. That is enough
to exercise the silence-based terminator.
"""
from __future__ import annotations

import numpy as np

from ..agent import FullDuplexAgent, StepOutput
from ..audio import FRAME_SIZE, SAMPLE_RATE, frame_rms, silence_frame


def _tone(freq: float, n_frames: int, amp: float = 0.25):
    """Generate a list of FRAME_SIZE tone frames with continuous phase."""
    total = n_frames * FRAME_SIZE
    t = np.arange(total, dtype=np.float32) / SAMPLE_RATE
    wave = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    # light fade to avoid clicks at burst edges
    fade = min(160, total // 4) if total else 0
    if fade:
        wave[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        wave[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return [wave[i : i + FRAME_SIZE] for i in range(0, total, FRAME_SIZE)]


class ConversationalMockAgent(FullDuplexAgent):
    """A toy full-duplex talker built from scheduled speech/silence bursts.

    Parameters
    ----------
    voice_freq:
        Carrier frequency, so the two mock speakers are audibly distinct.
    turns:
        Number of speak/listen cycles before winding down (lets the
        silence-terminator end the call naturally).
    """

    def __init__(
        self,
        name: str,
        *,
        speak_first: bool = False,
        voice_freq: float = 180.0,
        turns: int = 3,
        speak_frames: int = 18,    # ~1.4 s of speech
        seed: int = 0,
    ) -> None:
        super().__init__(name, speak_first=speak_first)
        self.voice_freq = voice_freq
        self.turns = turns
        self.speak_frames = speak_frames
        self._rng = np.random.default_rng(seed)
        self._queue: list[np.ndarray] = []
        self._pending_text: list[str] = []
        self._turns_done = 0
        self._backchannel_cooldown = 0

    async def start(self) -> None:
        await super().start()
        # The opener speaks immediately. The other waits to "listen" first.
        if self.speak_first:
            self._enqueue_turn(greeting=True)

    async def reset(self) -> None:
        self._queue.clear()
        self._pending_text.clear()
        self._turns_done = 0
        self._backchannel_cooldown = 0

    async def apply_config(self, *, system_prompt: str | None = None,
                           voice: str | None = None, seed: int | None = None) -> None:
        """A served mock takes its opener flag and seed per connection."""
        await self.reset()
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.speak_first:
            self._enqueue_turn(greeting=True)

    def _enqueue_turn(self, greeting: bool = False) -> None:
        jitter = int(self._rng.integers(-3, 4))
        n = max(6, self.speak_frames + jitter)
        self._queue.extend(_tone(self.voice_freq, n))
        self._pending_text.append("Hello there!" if greeting else f"({self.name} says something)")
        self._turns_done += 1

    async def step(self, heard: np.ndarray) -> StepOutput:
        heard_speech = frame_rms(heard) > 0.01

        # If we're idle and we hear the other talking, occasionally backchannel.
        if not self._queue and heard_speech and self._backchannel_cooldown == 0 \
                and self._turns_done < self.turns:
            self._queue.extend(_tone(self.voice_freq * 1.5, 2, amp=0.15))  # short "mhm"
            self._backchannel_cooldown = 10
        if self._backchannel_cooldown:
            self._backchannel_cooldown -= 1

        # When we go quiet and the other party has finished, take our next turn.
        if not self._queue and not heard_speech and self._turns_done < self.turns:
            # brief listen gap before responding
            if self._rng.random() < 0.5:
                self._enqueue_turn()

        if self._queue:
            frame = self._queue.pop(0)
            text = ""
            if self._pending_text and frame_rms(frame) > 0.05:
                text = self._pending_text.pop(0)
            return StepOutput(audio=frame, text=text)

        # Nothing left to say and all turns used: stay silent, so the bridge's
        # mutual-silence terminator can end the conversation.
        return StepOutput(audio=silence_frame())
