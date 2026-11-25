"""Attach text to audio segments, and derive utterances from audio.

Utterances here are defined by the audio segments, with text mapped onto them.
``recorder.conversation()`` is not used for this. It groups text by a 1.0 s
within-speaker gap, which can join separate turns into one utterance. During a
livelock it can merge a speaker's whole stream into a single utterance, which is
exactly where the echo detector needs fine resolution.

Only the audio is used for timing. PersonaPlex emits one text token per tick,
while Raon's text arrives as buffered WebSocket frames flushed on the next
step. Raon's text timestamps are therefore arrival times, jittered by gateway
queueing. Text is used for content, never for timing.
"""
from __future__ import annotations

import re

from .speech import Segment

# A text piece is attached to a segment if it falls between LEAD seconds before
# the segment's onset and LAG seconds after its end. Text may lead its audio
# (the model commits a token before the audio for it finishes decoding), so the
# window is asymmetric.
LEAD, LAG = 0.6, 0.3


def _clean(t: str) -> str:
    t = re.sub(r"\s+", " ", t or "").strip()
    t = t.replace(" ,", ",").replace(" .", ".").replace(" '", "'")
    return t


def align_text(segments: list[Segment], turns: list[dict], speaker_label: str,
               name: str) -> list[Segment]:
    """Attach raw per-frame text pieces to the segments they overlap.

    ``turns`` is the recorder's raw per-frame list [{t, speaker, text}].
    ``speaker_label`` is the speaker's name as recorded, and ``name`` is the
    model name to put on the output segments.
    """
    mine = [t for t in turns if t.get("speaker") == speaker_label]
    out = []
    for s in segments:
        lo, hi = s.t0 - LEAD, s.t1 + LAG
        txt = "".join(t["text"] for t in mine if lo <= t["t"] <= hi)
        out.append(Segment(i0=s.i0, i1=s.i1, speaker=name, text=_clean(txt)))
    return out


def utterances(segs_a: list[Segment], segs_b: list[Segment]) -> list[dict]:
    """Both speakers' segments merged and sorted by onset."""
    u = [{"speaker": s.speaker, "text": s.text,
          "t0": round(s.t0, 2), "t1": round(s.t1, 2)}
         for s in list(segs_a) + list(segs_b)]
    return sorted(u, key=lambda x: x["t0"])
