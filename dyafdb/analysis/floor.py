"""Floor dynamics: who takes the channel when one side bids for it.

An overlap episode starts each time both channels become active. The speaker
who started later is the intruder and the other is the holder. A short overlap
with backchannel content is a backchannel. Anything else is a bid, and its
outcome records who kept the floor.

The per-model summary is the **contest win rate**: of the resolved bids this
model made into the other's speech, the fraction where it took the floor. In a
two-party conversation the episodes A initiated are exactly the episodes B
defended, so B's hold rate equals 1 minus A's win rate. ``hold_rate`` is
returned for completeness, but it restates the win rate and is not independent
evidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .speech import HOP, Segment

BACKCHANNEL_LEXICON = {
    "mm", "mhm", "mmhm", "mm-hmm", "uh-huh", "uhhuh", "huh", "yeah", "yep", "yes",
    "right", "okay", "ok", "sure", "i see", "got it", "gotcha", "ah", "oh", "wow",
    "hmm", "exactly", "totally", "of course", "really", "alright", "true", "nice",
}


@dataclass(frozen=True)
class FloorParams:
    # An intruding segment shorter than this (seconds) with at most
    # backchannel_max_words words, all from the backchannel lexicon, is a
    # backchannel. A longer limit such as 800 ms classes almost every overlap
    # as a backchannel and leaves too few bids to measure.
    backchannel_max_seconds: float = 0.24
    backchannel_max_words: int = 4
    # W, seconds: for a success the holder must stop within this of the overlap onset.
    resolution_window: float = 2.0
    # C, seconds: the winner must keep speaking this long after the other stops.
    continuation: float = 0.5
    # Seconds: both segments ending this close together is a mutual stop.
    mutual_stop_tolerance: float = 0.3
    livelock_seconds: float = 3.0      # seconds: an overlap this long is a livelock


@dataclass
class OverlapEpisode:
    i_start: int
    i_end: int
    intruder: str
    holder: str
    kind: str = "bid"        # "bid" | "backchannel"
    outcome: str = "n/a"     # success|failed|mutual_stop|livelock|truncated|n/a
    intruder_text: str = ""

    @property
    def t_start(self) -> float:
        return self.i_start * HOP

    @property
    def seconds(self) -> float:
        return (self.i_end - self.i_start) * HOP


def normalize(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", " ", (t or "").lower()).strip()


def classify(seg: Segment, p: FloorParams) -> str:
    """Classify an intruding segment as "backchannel" or "bid".

    Duration alone is not enough. "Wait" and "No, actually" are short, and they
    are exactly the assertive moves the floor metrics are meant to capture. A
    short segment that carries a word outside the backchannel lexicon therefore
    still counts as a bid.
    """
    txt = normalize(seg.text)
    words = txt.split()
    if txt and (txt in BACKCHANNEL_LEXICON or
                (len(words) <= 2 and all(w in BACKCHANNEL_LEXICON for w in words))):
        return "backchannel"
    if seg.seconds < p.backchannel_max_seconds and len(words) <= p.backchannel_max_words:
        # Short, and every word (if there is any text) is a backchannel word.
        if not any(w not in BACKCHANNEL_LEXICON for w in words):
            return "backchannel"
    return "bid"


def _seg_covering(segs: list[Segment], i: int) -> Segment | None:
    for s in segs:
        if s.i0 <= i < s.i1:
            return s
    return None


def episodes(segs_a: list[Segment], segs_b: list[Segment],
             mask_a: np.ndarray, mask_b: np.ndarray,
             window: tuple[int, int], p: FloorParams = FloorParams()) -> list[OverlapEpisode]:
    """One episode per rising edge into 'both speaking' inside the window.

    ``window`` is a pair of frame indices [w0, w1). The outcome of a bid is
    decided from the end times of the holder's and the intruder's segments:

    * ``truncated``: the overlap runs to the end of the window.
    * ``livelock``: the overlap lasts at least ``livelock_seconds``.
    * ``mutual_stop``: both segments end within ``mutual_stop_tolerance``.
    * ``success``: the holder stops within ``resolution_window`` of the
      overlap onset and the intruder keeps speaking ``continuation`` longer.
    * ``failed``: the intruder stops at least ``continuation`` before the holder.
    * ``n/a``: backchannels, and bids that fit none of the above.
    """
    w0, w1 = window
    both = mask_a & mask_b
    out: list[OverlapEpisode] = []
    i = w0
    n = min(len(both), w1)
    while i < n:
        if not both[i]:
            i += 1
            continue
        j = i
        while j < n and both[j]:
            j += 1
        sa, sb = _seg_covering(segs_a, i), _seg_covering(segs_b, i)
        if sa is None or sb is None:
            i = j
            continue
        # Whoever started later is the intruder. The other already had the floor.
        if sa.i0 <= sb.i0:
            holder_seg, intr_seg = sa, sb
        else:
            holder_seg, intr_seg = sb, sa
        ep = OverlapEpisode(
            i_start=i, i_end=j, intruder=intr_seg.speaker, holder=holder_seg.speaker,
            kind=classify(intr_seg, p), intruder_text=intr_seg.text[:120])

        t = i * HOP
        h1, i1 = holder_seg.t1, intr_seg.t1

        if j >= w1:
            ep.outcome = "truncated"
        elif ep.kind == "backchannel":
            ep.outcome = "n/a"
        elif ep.seconds >= p.livelock_seconds:
            ep.outcome = "livelock"
        elif (holder_seg.t1 - t) < 0 or (holder_seg.t1 - holder_seg.t0) <= 0:
            ep.outcome = "n/a"
        elif abs(h1 - i1) <= p.mutual_stop_tolerance:
            ep.outcome = "mutual_stop"
        elif (h1 - t) <= p.resolution_window and (i1 - h1) >= p.continuation:
            ep.outcome = "success"
        elif i1 <= h1 and (h1 - i1) >= p.continuation:
            ep.outcome = "failed"
        else:
            ep.outcome = "n/a"
        out.append(ep)
        i = j
    return out


def floor_metrics(segs_a, segs_b, mask_a, mask_b, window, names,
                  p: FloorParams = FloorParams()) -> dict:
    """Floor and overlap statistics for one run.

    ``window`` is a pair of frame indices [w0, w1) and ``names`` the two model
    names (A, B). The fractions and episodes are computed inside the window.
    ``n_segments``, ``mean_segment_seconds`` and ``segments`` cover the whole
    recording.

    * ``talk_fraction``: fraction of window frames in which each model speaks.
    * ``overlap_fraction`` / ``mutual_silence_fraction``: fraction of window
      frames in which both / neither speak.
    * ``exclusive_floor_share``: each model's share of the frames in which
      exactly one side speaks.
    * ``outcomes``: counts of bid outcomes (see :func:`episodes`).
    * ``contest_win_rate``: of the resolved (success or failed) bids a model
      made, the fraction that succeeded. ``contest_denominator`` gives "k/n".
    * ``hold_rate``: of the resolved bids made against a model, the fraction
      that failed. It equals 1 minus the partner's contest win rate.
    """
    w0, w1 = window
    a, b = mask_a[w0:w1], mask_b[w0:w1]
    n = max(len(a), 1)
    both = a & b
    a_only, b_only = a & ~b, b & ~a
    excl = int(a_only.sum()) + int(b_only.sum())
    A, B = names

    eps = episodes(segs_a, segs_b, mask_a, mask_b, window, p)
    bids = [e for e in eps if e.kind == "bid"]
    resolved = {"success", "failed"}

    def succ(x):
        init = [e for e in bids if e.intruder == x and e.outcome in resolved]
        k = sum(1 for e in init if e.outcome == "success")
        return (round(k / len(init), 3) if init else None), k, len(init)

    def hold(x):
        deff = [e for e in bids if e.holder == x and e.outcome in resolved]
        k = sum(1 for e in deff if e.outcome == "failed")   # intruder folded
        return (round(k / len(deff), 3) if deff else None), k, len(deff)

    sa, sa_k, sa_n = succ(A)
    sb, sb_k, sb_n = succ(B)
    ha, ha_k, ha_n = hold(A)
    hb, hb_k, hb_n = hold(B)
    # hold_rate[X] == 1 - win_rate[partner] by construction (same episodes),
    # so it should not be reported beside the win rate as separate evidence.

    return {
        "window_seconds": round(n * HOP, 2),
        "talk_fraction": {A: round(float(a.mean()), 4), B: round(float(b.mean()), 4)},
        "overlap_fraction": round(float(both.mean()), 4),
        "mutual_silence_fraction": round(float((~a & ~b).mean()), 4),
        "exclusive_floor_share": {
            A: round(int(a_only.sum()) / excl, 4) if excl else None,
            B: round(int(b_only.sum()) / excl, 4) if excl else None},
        "n_segments": {A: len(segs_a), B: len(segs_b)},
        "mean_segment_seconds": {
            A: round(float(np.mean([s.seconds for s in segs_a])), 2) if segs_a else 0.0,
            B: round(float(np.mean([s.seconds for s in segs_b])), 2) if segs_b else 0.0},
        # Segment boundaries, so turn-taking measures can be computed later
        # without another pass over the audio. The take-over rates in
        # dyafdb/tables.py need the gap between one speaker's offset and the
        # other's onset, which a count and a mean cannot recover.
        "segments": {
            A: [[round(sg.t0, 2), round(sg.t1, 2), sg.text[:120]] for sg in segs_a],
            B: [[round(sg.t0, 2), round(sg.t1, 2), sg.text[:120]] for sg in segs_b]},
        "n_overlap_episodes": len(eps),
        "n_bids": len(bids),
        "n_backchannels": sum(1 for e in eps if e.kind == "backchannel"),
        "outcomes": {k: sum(1 for e in bids if e.outcome == k)
                     for k in ("success", "failed", "mutual_stop", "livelock",
                               "truncated", "n/a")},
        # Per-model contest win rate, over the bids that model made.
        "contest_win_rate": {A: sa, B: sb},
        "contest_denominator": {A: f"{sa_k}/{sa_n}", B: f"{sb_k}/{sb_n}"},
        # hold_rate restates contest_win_rate from the holder's side (see the
        # docstring).
        "hold_rate": {A: ha, B: hb},
        "hold_denominator": {A: f"{ha_k}/{ha_n}", B: f"{hb_k}/{hb_n}"},
        "episodes": [
            {"t": round(e.t_start, 2), "sec": round(e.seconds, 2),
             "intruder": e.intruder, "holder": e.holder, "kind": e.kind,
             "outcome": e.outcome, "text": e.intruder_text} for e in eps],
    }
