"""Records a two-party conversation to disk.

Produces:
  * ``<name>.stereo.wav``: agent A on the left channel, agent B on the right.
  * ``<name>.mix.wav``: mono down-mix, what a bystander would hear.
  * ``<name>.transcript.json``: a readable, sentence-grouped "conversation" and
    the raw per-frame timestamped text pieces ("turns").
"""
from __future__ import annotations

import json
import re

import numpy as np

from .audio import SAMPLE_RATE, write_wav

# Light cleanup for reassembled turns: collapse whitespace, drop the spaces that
# subword tokenizers leave before punctuation / apostrophes ("throat ." -> "throat.",
# "I 'm" -> "I'm").
_WS = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:%])")
_SPACE_BEFORE_APOS = re.compile(r"\s+(['’])")


def _readable(raw: str) -> str:
    s = _WS.sub(" ", raw)
    s = _SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = _SPACE_BEFORE_APOS.sub(r"\1", s)
    return s.strip()


class ConversationRecorder:
    def __init__(self, name_a: str, name_b: str) -> None:
        self.name_a = name_a
        self.name_b = name_b
        self._a: list[np.ndarray] = []
        self._b: list[np.ndarray] = []
        self.transcript: list[dict] = []

    def add(self, frame_a: np.ndarray, frame_b: np.ndarray) -> None:
        self._a.append(np.asarray(frame_a, dtype=np.float32))
        self._b.append(np.asarray(frame_b, dtype=np.float32))

    def add_text(self, t_seconds: float, speaker: str, text: str) -> None:
        # Keep the raw piece without stripping. Its leading spaces mark word
        # boundaries, which let consecutive pieces re-join into whole words and
        # contractions in conversation(). Stripping would turn
        # " so"+"re"+" throat" into "so re throat".
        if text:
            self.transcript.append({"t": round(t_seconds, 3), "speaker": speaker, "text": text})

    def conversation(self, max_gap: float = 1.0) -> list[dict]:
        """Group the per-frame text pieces into readable per-speaker turns.

        Full-duplex models often speak at the same time, so the per-frame pieces
        interleave (A,B,A,B,...) and grouping consecutive pieces would split
        every sentence. Instead, each speaker's pieces are grouped into
        utterances, which break only on a gap of more than ``max_gap`` seconds
        within that speaker. Utterances are then ordered by start time.
        Returns a list of ``{speaker, text, t_start, t_end}``.
        """
        by_speaker: dict[str, list] = {}
        for e in self.transcript:
            by_speaker.setdefault(e["speaker"], []).append((e["t"], e["text"]))
        utts: list[dict] = []
        for spk, pieces in by_speaker.items():
            cur: dict | None = None
            for t, txt in pieces:                 # already in time order
                if cur is None or t - cur["t_end"] > max_gap:
                    if cur is not None:
                        utts.append(cur)
                    cur = {"speaker": spk, "_raw": txt, "t_start": t, "t_end": t}
                else:
                    cur["_raw"] += txt
                    cur["t_end"] = t
            if cur is not None:
                utts.append(cur)
        utts.sort(key=lambda u: (u["t_start"], u["t_end"]))
        out: list[dict] = []
        for u in utts:
            txt = _readable(u["_raw"])
            if txt:
                out.append({"speaker": u["speaker"], "text": txt,
                            "t_start": round(u["t_start"], 2), "t_end": round(u["t_end"], 2)})
        return out

    @property
    def num_frames(self) -> int:
        return len(self._a)

    def _stack(self) -> tuple[np.ndarray, np.ndarray]:
        a = np.concatenate(self._a) if self._a else np.zeros(0, dtype=np.float32)
        b = np.concatenate(self._b) if self._b else np.zeros(0, dtype=np.float32)
        n = min(len(a), len(b))
        return a[:n], b[:n]

    def channels(self) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) = (agent_a, agent_b) float32 waveforms, trimmed to equal length."""
        return self._stack()

    def save(self, prefix: str) -> dict[str, str]:
        a, b = self._stack()
        stereo = np.stack([a, b], axis=1)               # (N, 2)
        mix = np.clip(0.5 * (a + b), -1.0, 1.0)

        paths = {
            "stereo": f"{prefix}.stereo.wav",
            "mix": f"{prefix}.mix.wav",
            "transcript": f"{prefix}.transcript.json",
        }
        write_wav(paths["stereo"], stereo, SAMPLE_RATE)
        write_wav(paths["mix"], mix, SAMPLE_RATE)
        with open(paths["transcript"], "w") as f:
            json.dump(
                {
                    "left": self.name_a,
                    "right": self.name_b,
                    "sample_rate": SAMPLE_RATE,
                    "duration_seconds": round(len(a) / SAMPLE_RATE, 3),
                    "conversation": self.conversation(),   # readable, sentence-grouped
                    "turns": self.transcript,              # raw per-frame pieces
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        return paths
