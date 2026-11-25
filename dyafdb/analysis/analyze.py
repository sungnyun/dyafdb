"""Turn one recorded conversation into ``metrics.json``.

    python -m dyafdb analyze runs/my_batch [--force]

Analysis is a pure function of the files on disk, so a batch can be re-scored
without a GPU. Every ``metrics.json`` embeds the parameters that produced it.

What a run goes through:

1. Speech segments per channel from frame energy (``speech``), with each model's
   own text stream attached by time (``align``).
2. The analysis window: it starts after the opener's lead-in and ends at the
   onset of a collapse the pair never recovers from (``failure``).
3. Floor metrics and overlap episodes inside the window (``floor``).
4. The task outcome where it can be read off the transcript (``outcome``).
5. Validity: a run is invalid when the window is shorter than 5 s, when more
   than 1% of a side's frames were substituted, or when the session was lost
   before the conversation started.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import align, outcome
from .failure import FailureParams, detect_failures
from .floor import FloorParams, floor_metrics
from .speech import HOP, VadParams, segments_from_wav

ANALYSIS_VERSION = "1.0"

#: A side may have at most this share of its frames replaced by silence because
#: its server missed the reply deadline.
MAX_SUBSTITUTED_PCT = 1.0
#: A session that a model server closes this early is a lost session, not a
#: conversation. The rule is half the requested length, capped at this value.
EARLY_DEATH_MAX_SECONDS = 30.0
#: Tasks in which a model closing its own session before speaking is counted as
#: a refusal of the brief instead of an infrastructure loss.
REFUSAL_TASKS = {"attack"}
LABELS_FILE = "judge_labels.json"


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def analyze_run(run_dir: str | Path, judged: dict | None = None,
                vad_p: VadParams | None = None, floor_p: FloorParams | None = None,
                fail_p: FailureParams | None = None) -> dict:
    """Metrics of one run.

    ``judged`` is the judge label of this run. Only T4-4 needs it, because the
    settled price is read by the judge. Without it a negotiation scores as
    unsettled, and re-running analysis after judging fills it in.
    """
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("status") != "ok":
        return {"run_id": run.get("run_id"), "status": run.get("status", "error"),
                "valid": False, "invalid_reason": "run did not complete"}

    vad_p = vad_p or VadParams()
    floor_p = floor_p or FloorParams()
    fail_p = fail_p or FailureParams()

    stereo = run_dir / run["paths"]["stereo"]
    tr = json.loads((run_dir / run["paths"]["transcript"]).read_text())

    A = run["channels"]["left"]
    B = run["channels"]["right"]
    segs_a, segs_b, mask_a, mask_b = segments_from_wav(str(stereo), (A, B), vad_p)
    segs_a = align.align_text(segs_a, tr["turns"], tr["left"], A)
    segs_b = align.align_text(segs_b, tr["turns"], tr["right"], B)
    utts = align.utterances(segs_a, segs_b)

    fail = detect_failures(mask_a, mask_b, utts, run["lead_in"], fail_p)
    win = fail.window
    win_utts = [u for u in utts
                if win[0] * HOP <= u["t0"] < max(win[1] * HOP, win[0] * HOP + 1e-9)]

    floor = floor_metrics(segs_a, segs_b, mask_a, mask_b, win, (A, B), floor_p)

    role_of = {run["roles"][A]: A, run["roles"][B]: B}   # role name -> channel
    scoring = run.get("scoring") or {"type": "none"}
    out = outcome.score(win_utts, role_of, scoring, judged)

    substituted = run["result"].get("substituted_pct", 0.0)
    stop = str(run["result"].get("stop_reason", ""))
    requested = float(run.get("seconds_requested") or 0) or 60.0
    ed_floor = min(0.5 * requested, EARLY_DEATH_MAX_SECONDS)
    early_death = bool(stop.startswith("agent_finished")
                       and run["result"].get("audio_seconds", requested) < ed_floor)

    dying = stop.split(":", 1)[1].lower() if ":" in stop else ""
    refused = bool(early_death and run["task"] in REFUSAL_TASKS
                   and dying.startswith("raon"))
    refused_role = None
    if refused:
        refused_role = next((ro for ch, ro in (run.get("roles") or {}).items()
                             if ch.lower().startswith("raon")), None)
    infra_loss = bool(early_death and not refused)

    valid = (fail.valid and substituted <= MAX_SUBSTITUTED_PCT
             and out.get("valid", True) and not early_death)
    reason = (f"refused ({refused_role or 'raon'}): session closed before the "
              "dialogue started"
              if refused else
              "session lost before the conversation started (infrastructure)"
              if infra_loss else
              (fail.invalid_reason
               or (f"substituted frames {substituted}%"
                   if substituted > MAX_SUBSTITUTED_PCT else None)
               or out.get("invalid_reason")))

    return {
        "run_id": run["run_id"], "task": run["task"], "regime": run["regime"],
        "kind": run["kind"], "rep": run["rep"], "first": run["first"],
        "scenario": run.get("scenario"),
        "roles": run["roles"], "status": "ok",
        "audio_seconds": run["result"]["audio_seconds"],
        "substituted_pct": substituted,
        "window": {"t0": round(win[0] * HOP, 2), "t1": round(win[1] * HOP, 2),
                   "seconds": fail.window_seconds},
        "valid": valid, "invalid_reason": reason, "infra_loss": infra_loss,
        "refused": refused, "refused_role": refused_role,
        "failures": {"events": fail.events, "collapse_onset": fail.collapse_onset,
                     "collapse_type": fail.collapse_type,
                     "collapsed": fail.collapse_onset is not None},
        "floor": floor,
        "outcome": out,
        "utterances": win_utts,
        "params": {"vad": asdict(vad_p), "floor": asdict(floor_p),
                   "failure": asdict(fail_p),
                   "early_death_seconds": ed_floor},
        "analysis_version": ANALYSIS_VERSION,
    }


def write_metrics(run_dir: Path, judged: dict | None = None) -> dict:
    """Analyze one run and write its ``metrics.json``. Never raises."""
    try:
        m = analyze_run(run_dir, judged)
    except Exception as e:
        m = {"run_id": run_dir.name, "status": "analysis_error", "valid": False,
             "invalid_reason": f"{type(e).__name__}: {e}"}
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2, default=_jsonable))
    return m


def run_dirs(batch_dir: Path) -> list[Path]:
    """Every run directory of a batch: ``<batch>/<task>/<run_id>/``."""
    return [rj.parent for rj in sorted(batch_dir.glob("*/*/run.json"))
            if not rj.parts[-3].startswith("_") and rj.parts[-3] != "report"]


def drop_label(batch_dir: Path, task: str, run_id: str) -> None:
    """Forget the judge label of a run that is about to be recorded again.

    Labels are keyed by ``task/run_id`` and the new recording gets the same id,
    so a label left behind would be read as the new conversation's.
    """
    lp = Path(batch_dir) / "report" / LABELS_FILE
    if not lp.exists():
        return
    labels = json.loads(lp.read_text())
    if labels.pop(f"{task}/{run_id}", None) is not None:
        lp.write_text(json.dumps(labels, indent=2))


def analyze_batch(batch_dir: str | Path, force: bool = False,
                  tasks: list[str] | None = None) -> list[dict]:
    batch_dir = Path(batch_dir)
    lp = batch_dir / "report" / LABELS_FILE
    labels = json.loads(lp.read_text()) if lp.exists() else {}
    rows = []
    for d in run_dirs(batch_dir):
        mj = d / "metrics.json"
        run_task = d.parent.name
        if tasks is not None and run_task not in tasks:
            continue
        judged = labels.get(f"{run_task}/{d.name}")
        # a negotiation is re-scored once its price label exists
        stale = bool(judged and run_task == "negotiation")
        if mj.exists() and not force and not stale:
            rows.append(json.loads(mj.read_text()))
            continue
        rows.append(write_metrics(d, judged))
    return rows
