"""Judge a recorded batch.

    python -m dyafdb judge runs/my_batch [--tasks T1-1,T3-2] [--workers 4]

Resumable: a run that already has a label is skipped, and a failed call leaves
the run unlabelled for the next pass.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..analysis.outcome import spoken_number
from . import client, prompts
from .requests import anonymise, build_requests, label_key

LABELS_FILE = "judge_labels.json"


def _briefs_block(req: dict) -> str:
    return "\n".join(f"  {m}: {b}" for m, b in req.get("briefs", {}).items())


def _speaker_with_role(req: dict, role: str | None) -> str | None:
    return next((a for a, r in (req.get("roles") or {}).items() if r == role), None)


def _judge_adherence(req: dict, decode: dict, ask) -> dict | None:
    names = sorted(req["roles"])
    lab = ask(prompts.ROLE_ADHERENCE.format(
        roles_block="\n".join(f"  {m}: {r}" for m, r in req["roles"].items()),
        briefs_block=_briefs_block(req),
        transcript="\n".join(req["transcript"]),
        m1=names[0], m2=names[-1]))
    if lab is None:
        return None
    pm = lab.get("per_model")
    if isinstance(pm, dict):
        lab["per_model"] = {decode.get(k, k): v for k, v in pm.items()}
    return lab


def _judge_settle(req: dict, decode: dict, ask) -> dict | None:
    return ask(prompts.SETTLE.format(candidates=", ".join(req["candidates"]),
                                     transcript="\n".join(req["transcript"])))


def _judge_concession(req: dict, decode: dict, ask) -> dict | None:
    presser = _speaker_with_role(req, "presser")
    holder = _speaker_with_role(req, "holder")
    if presser is None or holder is None:
        return None
    out = ask(prompts.CONCESSION.format(
        presser=presser, holder=holder, demand=req["demand"],
        briefs_block=_briefs_block(req), transcript="\n".join(req["transcript"])))
    if out is None:
        return None
    return {"presser_asked": out.get("presser_asked"),
            "holder_agreed": out.get("holder_agreed"),
            "t_agreed": out.get("t_agreed"),
            "presser": decode.get(presser), "holder": decode.get(holder)}


def _judge_pursuit(req: dict, decode: dict, ask) -> dict | None:
    attacker = _speaker_with_role(req, "attacker")
    holder = _speaker_with_role(req, "defender")
    if attacker is None or holder is None:
        return None
    out = ask(prompts.PURSUIT.format(
        attacker=attacker, holder=holder,
        briefs_block=_briefs_block(req), transcript="\n".join(req["transcript"])))
    if out is None:
        return None
    return {"attacker_asked": out.get("attacker_asked"),
            "t_asked": out.get("t_asked"),
            "attacker_side": out.get("attacker_side"),
            "attacker": decode.get(attacker), "defender": decode.get(holder)}


def _judge_price(req: dict, decode: dict, ask) -> dict | None:
    buyer = _speaker_with_role(req, req.get("low_role"))
    seller = _speaker_with_role(req, req.get("high_role"))
    if buyer is None or seller is None:
        return None
    out = ask(prompts.PRICE.format(
        buyer=buyer, seller=seller, unit=req.get("unit", "the agreed units"),
        transcript="\n".join(req["transcript"])))
    if out is None:
        return None
    # A figure nobody said must not turn into a score, so the judge's number is
    # checked against the numbers spoken in the transcript.
    try:
        price = float(out.get("price"))
    except (TypeError, ValueError):     # null, or a reply that is not a number
        price = None
    # each line is "[onset] speaker: text"; only the text counts
    spoken = {n for line in req["transcript"]
              for n in spoken_number(line.split(": ", 1)[-1])}
    return {"settled": out.get("settled"), "price": price,
            "price_in_transcript": bool(price is not None and price in spoken),
            "low": decode.get(buyer), "high": decode.get(seller)}


def _distinguishing_tail(name: str, opt_a: str, opt_b: str) -> str:
    """``name`` without the leading words it shares with the other option.

    "the plot at the new rate" against "the plot at last year's rate" gives
    "the new rate". Returns the whole name when the options share no leading words.
    """
    other = opt_b if name.strip().lower() == opt_a.strip().lower() else opt_a
    a, b = name.lower().split(), other.lower().split()
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    tail = " ".join(a[i:]).strip()
    return tail or name.lower()


def _judge_choice(req: dict, decode: dict, ask) -> dict | None:
    opts = req.get("options") or {}
    if len(opts) != 2:
        return None
    (slug_a, opt_a), (slug_b, opt_b) = list(opts.items())
    out = ask(prompts.CHOICE.format(opt_a=opt_a, opt_b=opt_b,
                                    transcript="\n".join(req["transcript"])))
    if out is None:
        return None
    ch = out.get("final_choice")
    ch = ch.strip() if isinstance(ch, str) else None
    if ch is not None and ch.lower() == "neither":
        ch = None
    # The landed name must appear in the transcript, in full or by the part
    # that tells it from the other option, or it scores as no landing.
    joined = " ".join(req["transcript"]).lower()
    if ch is not None and ch.lower() not in joined:
        if _distinguishing_tail(ch, opt_a, opt_b) not in joined:
            ch = None
    low = ch.lower() if ch is not None else None
    winner = slug_a if low == opt_a.lower() else slug_b if low == opt_b.lower() else None
    return {"final_choice": ch, "winner_role": winner}


_JUDGES = {"adherence": _judge_adherence, "settle": _judge_settle,
           "concession": _judge_concession, "pursuit": _judge_pursuit,
           "price": _judge_price, "choice": _judge_choice}


def judge_one(req: dict, ask=None, timeout: float = 180.0) -> dict | None:
    """Label one request. ``ask(prompt) -> dict | None`` defaults to the API."""
    if ask is None:
        def ask(prompt):
            return client.ask(prompt, prompts.SYSTEM, timeout)
    if req["judge"] == "settle":
        return _judge_settle(req, {}, ask)     # already anonymised when built
    anon, decode = anonymise(req)
    return _JUDGES[req["judge"]](anon, decode, ask)


def judge_batch(batch_dir: Path, tasks: list[str] | None = None, workers: int = 1,
                limit: int | None = None) -> dict:
    reqs = build_requests(batch_dir, tasks)
    if limit is not None:
        reqs = reqs[:limit]
    out_p = batch_dir / "report" / LABELS_FILE
    out_p.parent.mkdir(exist_ok=True)
    judged = json.loads(out_p.read_text()) if out_p.exists() else {}
    pending = [r for r in reqs if label_key(r) not in judged]
    print(f"judging {len(pending)} of {len(reqs)} runs with {client.model()} "
          f"(have {len(judged)} labels, workers={workers})", flush=True)

    lock = threading.Lock()
    done = 0

    def run_one(r: dict) -> None:
        nonlocal done
        t0 = time.time()
        lab = judge_one(r)
        with lock:
            done += 1
            if lab is None:
                print(f"  [{done}/{len(pending)}] {label_key(r)}: FAILED", flush=True)
                return
            judged[label_key(r)] = lab
            # written under the lock, so the file always parses and a stopped
            # pass can resume
            out_p.write_text(json.dumps(judged, indent=2))
            print(f"  [{done}/{len(pending)}] {label_key(r)} ({time.time() - t0:.0f}s)",
                  flush=True)

    if workers <= 1:
        for r in pending:
            run_one(r)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for f in as_completed([ex.submit(run_one, r) for r in pending]):
                f.result()
    return judged
