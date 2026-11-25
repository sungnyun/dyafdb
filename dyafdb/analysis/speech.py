"""Speech activity from the two recorded channels.

This module uses an energy VAD rather than a learned VAD, for two reasons.

First, each channel is one model's own decoder output, with no room, microphone,
crosstalk or background speaker. Its RMS distribution is strongly bimodal
(digital silence vs synthesised speech), and energy thresholding works well on
such a signal.

Second, it keeps the analysis on the bridge's frame grid. Working on the native
1920-sample Mimi frame puts every segment boundary on an integer frame index,
the same unit the bridge uses for everything else. All overlap arithmetic is
then exact integer set operations, with no resampling and no float drift. A
learned VAD such as Silero would need 24 kHz to 16 kHz resampling and
512-sample windows that do not divide the 80 ms frame, so every boundary would
be requantised.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import soundfile as sf

FRAME = 1920          # samples per 80 ms frame
HOP = 0.08            # seconds per frame


@dataclass(frozen=True)
class VadParams:
    on_threshold: float = 0.010    # frame RMS at which speech starts
    off_threshold: float = 0.004   # hysteresis: speech continues until RMS drops below this
    min_speech: float = 0.16       # seconds (2 frames). Shorter segments are dropped
    merge_gap: float = 0.32        # seconds (4 frames). Pauses up to this long are merged


@dataclass(frozen=True)
class Segment:
    i0: int               # inclusive start frame
    i1: int               # exclusive end frame
    speaker: str = ""
    text: str = ""

    @property
    def t0(self) -> float:
        return self.i0 * HOP

    @property
    def t1(self) -> float:
        return self.i1 * HOP

    @property
    def seconds(self) -> float:
        return (self.i1 - self.i0) * HOP


def load_stereo(path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (left, right, sample_rate). Left = agent A, right = agent B."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] < 2:
        raise ValueError(f"{path} is not stereo")
    return x[:, 0], x[:, 1], sr


def frame_rms(x: np.ndarray, frame: int = FRAME) -> np.ndarray:
    n = (len(x) // frame) * frame
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    f = x[:n].reshape(-1, frame).astype(np.float64)
    return np.sqrt((f * f).mean(axis=1))


def speech_mask(x: np.ndarray, p: VadParams = VadParams()) -> np.ndarray:
    """Per-frame boolean speech mask with Schmitt-trigger hysteresis.

    With a single threshold, the mask flips on and off through the decay tail of
    every syllable. One utterance then splits into many short segments and
    produces overlap episodes that did not happen. Hysteresis prevents this.
    """
    rms = frame_rms(x)
    on, off = p.on_threshold, p.off_threshold
    mask = np.zeros(len(rms), dtype=bool)
    active = False
    for i, v in enumerate(rms):
        if active:
            active = v >= off
        else:
            active = v >= on
        mask[i] = active
    return mask


def mask_to_segments(mask: np.ndarray, p: VadParams = VadParams(),
                     speaker: str = "") -> list[Segment]:
    """Contiguous speech runs, gap-merged then minimum-duration filtered.

    Gaps are merged before short segments are filtered, so an utterance broken
    by a 160 ms breath becomes one segment instead of two short pieces that are
    both discarded.
    """
    if mask.size == 0:
        return []
    d = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1) + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask))

    merge = max(int(round(p.merge_gap / HOP)), 0)
    merged: list[list[int]] = []
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] <= merge:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    min_f = max(int(round(p.min_speech / HOP)), 1)
    return [Segment(i0=s, i1=e, speaker=speaker)
            for s, e in merged if (e - s) >= min_f]


def segments_from_wav(path: str, names: tuple[str, str],
                      p: VadParams = VadParams()) -> tuple[list[Segment], list[Segment], np.ndarray, np.ndarray]:
    """(segments_A, segments_B, mask_A, mask_B), masks trimmed to equal length."""
    left, right, _ = load_stereo(path)
    ma, mb = speech_mask(left, p), speech_mask(right, p)
    n = min(len(ma), len(mb))
    ma, mb = ma[:n], mb[:n]
    return (mask_to_segments(ma, p, names[0]), mask_to_segments(mb, p, names[1]), ma, mb)
