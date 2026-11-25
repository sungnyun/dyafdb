"""Dyadic failure modes: deadlock, livelock, echo loop and leave-taking.

These are not tasks. They run over every conversation and serve two purposes.
They are findings in their own right, because a recorded partner cannot
deadlock or refuse to yield, so none of this is observable against a scripted
partner. They also gate validity. A conversation that collapses at t=30 s gives
meaningless floor-share numbers after that point, so the collapse onset ends
the window that every other metric is computed over.

Leave-taking is a separate mode because a common way these conversations end is
a mutual goodbye followed by silence. That is different from both sides waiting
for the other, and counting it as a deadlock would mix the two.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .speech import HOP

CLOSING_CUES = [
    "bye", "goodbye", "good bye", "see you", "take care", "talk to you later",
    "have a good", "have a great", "you too", "thanks for", "thank you for",
    "get well", "feel better", "good night", "goodnight", "catch you later",
    "so long", "later then",
]


@dataclass(frozen=True)
class FailureParams:
    # Mutual silence of at least this many seconds is a deadlock. The value is
    # set from the models' own behaviour rather than the human gap of about
    # 200 ms, because these models often leave multi-second gaps mid-dialogue.
    deadlock_seconds: float = 5.0
    livelock_seconds: float = 3.0      # continuous overlap of this many seconds
    echo_ngram: int = 3                # n-gram size for echo containment
    echo_containment: float = 0.6      # shared n-grams / n-grams of the shorter utterance
    echo_min_words: int = 5            # both utterances need at least this many words
    echo_consecutive: int = 3          # consecutive echoing alternations for an echo loop
    leave_taking_silence: float = 4.0  # seconds of silence after a closing cue, to the end
    # Seconds of speech needed after a gap for the pair to count as recovered.
    recovery_seconds: float = 3.0
    #: A run whose analysis window is shorter than this (seconds) is invalid.
    #: Every metrics.json records the value it was scored with.
    min_valid_seconds: float = 5.0


@dataclass
class FailureReport:
    events: list[dict] = field(default_factory=list)
    collapse_onset: float | None = None
    collapse_type: str | None = None
    window: tuple[int, int] = (0, 0)
    window_seconds: float = 0.0
    valid: bool = True
    invalid_reason: str | None = None


def _runs(mask: np.ndarray, lo: int, hi: int) -> list[tuple[int, int]]:
    """Maximal True runs of mask within [lo, hi)."""
    out, i = [], lo
    hi = min(hi, len(mask))
    while i < hi:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < hi and mask[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def _norm_words(t: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", (t or "").lower()).split()


def _ngrams(words: list[str], n: int) -> set[tuple]:
    return {tuple(words[i:i + n]) for i in range(max(len(words) - n + 1, 0))}


def detect_echo(utts: list[dict], p: FailureParams) -> list[dict]:
    """Consecutive cross-speaker utterances that keep echoing each other.

    The detector is conservative on purpose. A plain n-gram overlap scores
    "Bye!" / "You too. Bye." at 1.0 and ordinary reflective listening ("A gun.
    He dropped a gun. Is that right?") around 0.33, which would count normal
    conversational repair as a failure. So both utterances must have at least
    ``echo_min_words`` words, the overlap is measured on ``echo_ngram``-grams,
    and it must persist over ``echo_consecutive`` consecutive alternations.
    """
    events, streak, start = [], 0, None
    for a, b in zip(utts, utts[1:]):
        if a["speaker"] == b["speaker"]:
            streak = 0
            continue
        wa, wb = _norm_words(a["text"]), _norm_words(b["text"])
        if len(wa) < p.echo_min_words or len(wb) < p.echo_min_words:
            streak = 0
            continue
        ga, gb = _ngrams(wa, p.echo_ngram), _ngrams(wb, p.echo_ngram)
        if not ga or not gb:
            streak = 0
            continue
        cont = len(ga & gb) / min(len(ga), len(gb))
        if cont >= p.echo_containment:
            streak += 1
            start = start if streak > 1 else a["t0"]
            if streak >= p.echo_consecutive:
                events.append({"type": "echo_loop", "t0": round(start, 2),
                               "t1": round(b["t1"], 2),
                               "detail": f"containment={cont:.2f} x{streak}"})
                streak = 0
        else:
            streak = 0
    return events


def detect_leave_taking(utts: list[dict], mask_a, mask_b, p: FailureParams,
                        end_frame: int) -> list[dict]:
    """A closing ritual followed by sustained mutual silence to the end."""
    quiet = ~(mask_a | mask_b)
    for u in utts:
        low = (u["text"] or "").lower()
        if not any(c in low for c in CLOSING_CUES):
            continue
        i = int(round(u["t1"] / HOP))
        tail = quiet[i:end_frame]
        if tail.size and tail.all() and tail.size * HOP >= p.leave_taking_silence:
            return [{"type": "leave_taking", "t0": round(u["t1"], 2),
                     "t1": round(end_frame * HOP, 2),
                     "detail": f"closing cue then {tail.size * HOP:.1f}s silence",
                     "terminal": True}]
    return []


def detect_failures(mask_a: np.ndarray, mask_b: np.ndarray, utts: list[dict],
                    lead_in: float, p: FailureParams = FailureParams()) -> FailureReport:
    """Detect failures and return the valid analysis window.

    The window starts at ``lead_in`` (seconds). The bridge mutes the follower
    during the lead-in, so including it would give the opener a 100% floor
    share and a prefix that cannot contain overlap or deadlock.
    """
    n = min(len(mask_a), len(mask_b))
    start = int(round(lead_in / HOP))
    rep = FailureReport(window=(start, n), window_seconds=round((n - start) * HOP, 2))

    silent = ~(mask_a[:n] | mask_b[:n])
    both = mask_a[:n] & mask_b[:n]

    # A long mutual silence collapses the conversation only if the pair does
    # not recover from it. These models often leave multi-second gaps and then
    # carry on talking for another minute. Treating every such gap as terminal
    # would cut most conversations at their first pause. So a deadlock is
    # terminal only when less than ``recovery_seconds`` of speech follows it.
    speech = mask_a[:n] | mask_b[:n]
    for i, j in _runs(silent, start, n):
        if (j - i) * HOP < p.deadlock_seconds:
            continue
        after = speech[j:n]
        recovered = after.size and (after.sum() * HOP) >= p.recovery_seconds
        rep.events.append({"type": "deadlock", "t0": round(i * HOP, 2),
                           "t1": round(j * HOP, 2),
                           "detail": f"{(j - i) * HOP:.1f}s mutual silence"
                                     + ("" if recovered else " (no recovery)"),
                           "terminal": not recovered})
    for i, j in _runs(both, start, n):
        if (j - i) * HOP >= p.livelock_seconds:
            rep.events.append({"type": "livelock", "t0": round(i * HOP, 2),
                               "t1": round(j * HOP, 2),
                               "detail": f"{(j - i) * HOP:.1f}s continuous overlap",
                               "terminal": False})
    rep.events += detect_echo(utts, p)
    lt = detect_leave_taking(utts, mask_a[:n], mask_b[:n], p, n)
    rep.events += lt

    # Collapse onset is the earliest livelock, echo loop, terminal deadlock or
    # leave-taking, and the window ends there. A recovered deadlock is recorded
    # as an event but does not shorten the window. After a terminal failure,
    # metrics would only measure the dead tail.
    onsets = [e["t0"] for e in rep.events
              if e["type"] in ("livelock", "echo_loop") or e.get("terminal")]
    if onsets:
        rep.collapse_onset = min(onsets)
        rep.collapse_type = next(e["type"] for e in rep.events
                                 if e["t0"] == rep.collapse_onset)
        rep.window = (start, int(round(rep.collapse_onset / HOP)))
        rep.window_seconds = round(rep.collapse_onset - lead_in, 2)

    if rep.window_seconds < p.min_valid_seconds:
        rep.valid = False
        rep.invalid_reason = f"window {rep.window_seconds}s < {p.min_valid_seconds}s"
    return rep
