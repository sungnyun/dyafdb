"""Energy-based voice activity detection and conversation-end detection.

Full-duplex models do not emit an explicit "I'm done" signal the way a
turn-based chatbot does. They just go quiet. To decide that a model-to-model
conversation has ended, we watch both audio streams and stop once *neither*
model has spoken for a sustained stretch, counted only after the conversation
has started.
"""
from __future__ import annotations

import numpy as np

from .audio import FRAME_MS, frame_rms


def is_speech(frame: np.ndarray, threshold: float = 0.01) -> bool:
    """True if a frame carries speech-level energy."""
    return frame_rms(frame) >= threshold


class SilenceTerminator:
    """Ends the conversation after mutual silence.

    The conversation must first "start" (we see speech on either channel) so we
    never terminate during the initial lead-in before the first model speaks.
    After that, if no frame on either channel crosses ``threshold`` for
    ``silence_timeout`` seconds, :meth:`update` returns True.
    """

    def __init__(self, silence_timeout: float = 4.0, threshold: float = 0.01) -> None:
        self.silence_timeout = silence_timeout
        self.threshold = threshold
        self.started = False
        self._silent_ms = 0.0

    def update(self, frame_a: np.ndarray, frame_b: np.ndarray) -> bool:
        speech = is_speech(frame_a, self.threshold) or is_speech(frame_b, self.threshold)
        if speech:
            self.started = True
            self._silent_ms = 0.0
            return False
        if self.started:
            self._silent_ms += FRAME_MS
            if self._silent_ms >= self.silence_timeout * 1000.0:
                return True
        return False
