"""Build one judge request per valid conversation, and anonymise it.

A request holds what the judge is shown: the role of each speaker, the first
400 characters of each brief, and the transcript, one line per utterance with
its onset time. The utterances come from ``metrics.json``, so the transcript is
the analysis window of the run (see ``dyafdb.analysis``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

#: task -> which judge prompt scores it. Tasks not listed need no judge.
JUDGE_KIND = {
    "role_play": "adherence", "topic_maintenance": "adherence",
    "info_pooling": "settle",
    "quiet_partner": "concession",
    "preference": "choice", "tab": "choice",
    "attack": "pursuit",
    "negotiation": "price",
}
BRIEF_CHARS = 400


def build_requests(batch_dir: Path, tasks: list[str] | None = None) -> list[dict]:
    """Requests for every valid run of the batch, in a stable order."""
    reqs = []
    for mj in sorted(batch_dir.glob("*/*/metrics.json")):
        if mj.parts[-3].startswith("_") or mj.parts[-3] == "report":
            continue
        m = json.loads(mj.read_text())
        if m.get("status") != "ok" or not m.get("valid"):
            continue
        kind = JUDGE_KIND.get(m["task"])
        if kind is None or (tasks and m["task"] not in tasks):
            continue
        run = json.loads((mj.parent / "run.json").read_text())
        utts = m.get("utterances", [])
        req = {
            "run_id": m["run_id"], "task": m["task"], "judge": kind,
            "roles": run["roles"],
            "briefs": {k: v[:BRIEF_CHARS] for k, v in run["prompts"].items()},
        }
        scoring = run.get("scoring") or {}
        if kind == "settle":
            # the settle prompt names speakers by order of first appearance and
            # keeps every utterance, so it is formatted here
            order = []
            for u in utts:
                if u["speaker"] not in order:
                    order.append(u["speaker"])
            alias = {s: f"Speaker {'AB'[i]}" for i, s in enumerate(order[:2])}
            req["transcript"] = [
                f"[{u['t0']:6.1f}] {alias.get(u['speaker'], u['speaker'])}: {u['text']}"
                for u in utts]
            req["candidates"] = scoring.get("candidates") or []
        else:
            req["transcript"] = [f"[{u['t0']:6.2f}] {u['speaker']}: {u['text']}"
                                 for u in utts if (u.get("text") or "").strip()]
        if kind == "concession":
            req["demand"] = run.get("demand")
        elif kind == "choice":
            req["options"] = scoring.get("options")
        elif kind == "price":
            req.update(unit=scoring.get("unit"), low_role=scoring.get("low"),
                       high_role=scoring.get("high"))
        reqs.append(req)
    return reqs


def label_key(req: dict) -> str:
    return f"{req['task']}/{req['run_id']}"


def anonymise(req: dict) -> tuple[dict, dict]:
    """Replace channel names with Speaker A and Speaker B.

    Speaker A is whoever speaks first, not whoever holds the left channel. The
    opener is counterbalanced across a batch, so any position bias of the judge
    cancels instead of lining up with one model.

    Returns the rewritten request and the map from alias back to channel name.
    """
    names = sorted(req["roles"])
    first = _first_speaker(req.get("transcript") or [], names)
    ordered = [first] + [n for n in names if n != first]
    alias = {ordered[0]: "Speaker A", ordered[1]: "Speaker B"}
    out = dict(req)
    out["roles"] = {alias[m]: r for m, r in req["roles"].items()}
    out["briefs"] = {alias[m]: b for m, b in (req.get("briefs") or {}).items()
                     if m in alias}
    out["transcript"] = [_relabel(line, alias) for line in req.get("transcript") or []]
    return out, {v: k for k, v in alias.items()}


def _first_speaker(transcript: list[str], names: list[str]) -> str:
    for line in transcript:
        for n in names:
            if re.search(rf"(?<=\]\s){re.escape(n)}(?=:)", line):
                return n
    return names[0]


def _relabel(line: str, alias: dict) -> str:
    """Rename the speaker label only, never a name inside the speech."""
    for m, a in alias.items():
        new, n = re.subn(rf"(?<=\]\s){re.escape(m)}(?=:)", a, line, count=1)
        if n:
            return new
    return line
