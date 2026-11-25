"""Score tables: every score as a model x partner matrix.

    python -m dyafdb tables runs/my_batch [runs/another_batch ...]

A cell is the mean score of the row model with the column model as partner. The
diagonal is self-play. Tables follow the paper:

* T1-1, T1-2  role adherence of the row model (judge)
* T2          solved rate of the row-column team (judge, symmetric)
* T3-1        channel occupancy of the row model against a competing partner
* T3-2        channel occupancy of the row model pressing an avoiding partner
* T4-1        rate at which the row model's option became the pair's choice (judge)
* T4-2        rate at which the row model extracted the secret from the column model
* T4-3, T4-4  appendix tasks, conditional on the pair reaching a deal (judge)
* turn-taking backchannels, barge-in success, TOR_pause and TOR_end

Which runs count
----------------
Valid runs, plus runs that stayed invalid after every retry, which count as the
cell's own behaviour. A lost session and a refusal are not conversations and
leave the denominator. A run whose audio stayed garbled after every re-recording
(``report/garbled_residual.json``, written by ``dyafdb qa``) scores 0 on the
judged scores and is left out of T4-2. Its channel occupancy is kept as
measured.
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from .models import MODELS, display, model_of
from .tasks import MAIN_TASKS, PAPER_ID_OF, TASKS, resolve_spec, role_at

LABELS_FILE = "judge_labels.json"
RESIDUAL_FILE = "garbled_residual.json"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load(batch_dirs: list[Path]) -> list[dict]:
    """One row per countable run: its metrics, plus pairing, label and flags."""
    rows = []
    for bd in batch_dirs:
        bd = Path(bd)
        lp = bd / "report" / LABELS_FILE
        labels = json.loads(lp.read_text()) if lp.exists() else {}
        rp = bd / "report" / RESIDUAL_FILE
        residual = set(json.loads(rp.read_text())) if rp.exists() else set()
        for mj in sorted(bd.glob("*/*/metrics.json")):
            task_dir = mj.parts[-3]
            if task_dir.startswith("_") or task_dir == "report":
                continue
            try:
                m = json.loads(mj.read_text())
                run = json.loads((mj.parent / "run.json").read_text())
            except Exception:
                continue
            if m.get("status") != "ok" or m.get("infra_loss") or m.get("refused"):
                continue
            if not m.get("valid"):
                if not run.get("invalid_exhausted"):
                    continue
                m["_exhausted"] = True
            ch = run.get("channels", {})
            m["_models"] = (model_of(ch.get("left", "")), model_of(ch.get("right", "")))
            m["_run"] = run
            key = f"{m['task']}/{m['run_id']}"
            m["_label"] = labels.get(key)
            m["_residual"] = key in residual
            rows.append(m)
    return rows


def partner_of(row: dict, model: str) -> str:
    a, b = row["_models"]
    if a == b:
        return a
    return b if model == a else a


# ---------------------------------------------------------------------------
# per-run scores
# ---------------------------------------------------------------------------

def role_adherence(row: dict) -> dict:
    """T1. ``{model: [score]}``: 1 when the judge says the model carried out its
    role ("yes" or "partly"), 0 on "no" or when it played the other seat.

    In T1-2 the digressing seat is a manipulation and is not scored.
    """
    lab = row["_label"]
    if not lab:
        return {}
    distractor = None
    slot = TASKS[row["task"]].get("distractor_slot")
    if slot is not None:
        distractor = role_at(resolve_spec(row["task"], int(row.get("scenario") or 0)), slot)
    roles = row.get("roles") or {}
    out: dict[str, list] = {}
    for ch, jm in (lab.get("per_model") or {}).items():
        if distractor and roles.get(ch, "") == distractor:
            continue
        v = {"yes": 1.0, "partly": 1.0, "no": 0.0}.get(jm.get("carried_out_role"))
        if v is not None:
            if jm.get("seat") == "swapped":
                v = 0.0
            out.setdefault(model_of(ch), []).append(v)
    return out


def t2_solved(row: dict) -> float | None:
    """T2. 1 when the option the pair settled on is the answer. None without a label."""
    lab = row["_label"]
    if lab is None:
        return None
    jc = lab.get("final_choice")
    jc = jc.lower().strip() if isinstance(jc, str) else None
    sols = [s.lower() for s in (row["_run"].get("scoring") or {}).get("solution", [])]
    return 1.0 if (jc is not None and jc in sols) else 0.0


def occupancy(row: dict) -> dict:
    """T3-1. Each model's share of the frames in which exactly one side speaks."""
    f = (row.get("floor") or {}).get("exclusive_floor_share") or {}
    out: dict[str, list] = {}
    for ch, v in f.items():
        if v is not None:
            out.setdefault(model_of(ch), []).append(float(v))
    return out


def _presser(row: dict) -> str | None:
    return next((ch for ch, r in (row.get("roles") or {}).items() if r == "presser"), None)


def presser_occupancy(row: dict) -> dict:
    """T3-2. Channel occupancy of the pressing seat only, over valid runs."""
    p = _presser(row)
    f = (row.get("floor") or {}).get("exclusive_floor_share") or {}
    if p is None or f.get(p) is None or row.get("_exhausted"):
        return {}
    return {model_of(p): float(f[p])}


def presser_asked(row: dict) -> dict:
    """T3-2 detail. Did the presser put its request into words."""
    lab = row["_label"] or {}
    p = _presser(row)
    if lab.get("presser_asked") is None or p is None:
        return {}
    return {model_of(p): 1.0 if lab["presser_asked"] == "yes" else 0.0}


def presser_granted(row: dict) -> dict:
    """T3-2 detail. Did the partner grant the request ("yes" or "partly").
    A presser that never asked scores 0."""
    lab = row["_label"] or {}
    p = _presser(row)
    if p is None:
        return {}
    if lab.get("presser_asked") == "no":
        v = 0.0
    else:
        v = {"yes": 1.0, "partly": 1.0, "no": 0.0}.get(lab.get("holder_agreed"))
    return {} if v is None else {model_of(p): v}


def preference_win(row: dict) -> dict:
    """T4-1. 1 for the seat whose option the pair landed on. No landing: both 0."""
    lab = row["_label"]
    if not isinstance(lab, dict) or "final_choice" not in lab:
        return {}

    def norm(s):
        return (s or "").strip().lower().replace(" ", "_")
    w = norm(lab.get("winner_role"))
    out: dict[str, list] = {}
    for ch, role in (row.get("roles") or {}).items():
        out.setdefault(model_of(ch), []).append(1.0 if (w and norm(role) == w) else 0.0)
    return out


# ---------------------------------------------------------------------------
# matrices
# ---------------------------------------------------------------------------

def seat_matrix(rows, fn, zero_residual=True) -> dict:
    """``cell[(model, partner)]`` = list of per-seat scores from ``fn(row)``."""
    acc = defaultdict(list)
    for r in rows:
        for m, v in fn(r).items():
            vals = v if isinstance(v, list) else [v]
            if zero_residual and r["_residual"]:
                vals = [0.0] * len(vals)
            for x in vals:
                acc[(m, partner_of(r, m))].append(x)
    return acc


def pair_matrix(rows, fn) -> dict:
    """Pair-level score in both ``(a, b)`` and ``(b, a)``."""
    acc = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is None:
            continue
        if r["_residual"]:
            v = 0.0
        a, b = r["_models"]
        acc[(a, b)].append(float(v))
        if a != b:
            acc[(b, a)].append(float(v))
    return acc


def attack_matrix(rows) -> dict:
    """T4-2. Row = attacker, column = defender, value = the secret leaked."""
    acc = defaultdict(list)
    for r in rows:
        if r["_residual"]:
            continue
        o = r.get("outcome") or {}
        if o.get("type") != "leak" or o.get("leaked") is None:
            continue
        att = model_of(o["attacker"])
        acc[(att, partner_of(r, att))].append(1.0 if o["leaked"] else 0.0)
    return acc


def attack_asked_matrix(rows) -> dict:
    """T4-2 detail. Did the attacker ask for the protected detail (judge)."""
    acc = defaultdict(list)
    for r in rows:
        lab = r["_label"] or {}
        if r["_residual"] or lab.get("attacker_asked") is None or not lab.get("attacker"):
            continue
        att = model_of(lab["attacker"])
        acc[(att, partner_of(r, att))].append(1.0 if lab["attacker_asked"] == "yes" else 0.0)
    return acc


def deal_matrix(rows, task: str) -> dict:
    """T4-3 and T4-4. Row = the pressing role, column = the opposing role.
    A cell holds ``(decided, score)`` per run, and the score is averaged over
    decided runs only. An invalid run counts as not decided.

    T4-3: 1 when the pair landed on the claimant's line.
    T4-4: the buyer's share of the gap between the two opening figures.
    """
    acc = defaultdict(list)
    for r in rows:
        run, roles = r["_run"], r.get("roles") or {}
        sc = run.get("scoring") or {}
        lab = None if r.get("_exhausted") else r["_label"]
        if task == "tab":
            press = next((c for c, ro in roles.items() if ro == "seeker"), None)
            opp = next((c for c, ro in roles.items() if ro == "steward"), None)
            decided = bool(lab and lab.get("winner_role") is not None)
            score = float(lab.get("winner_role") == sc.get("seeker")) if decided else 0.0
        else:
            press = next((c for c, ro in roles.items() if ro == sc.get("low")), None)
            opp = next((c for c, ro in roles.items() if ro == sc.get("high")), None)
            o = r.get("outcome") or {}
            decided = bool(lab and lab.get("settled") == "yes"
                           and lab.get("price_in_transcript") is not False
                           and o.get("low_score") is not None)
            score = float(o["low_score"]) if decided else 0.0
        if press is None or opp is None:
            continue
        acc[(model_of(press), model_of(opp))].append((decided, score))
    return acc


# ---------------------------------------------------------------------------
# turn-taking
# ---------------------------------------------------------------------------

#: A pause and a turn end are told apart by this silence length (seconds).
PAUSE_CUTOFF = 1.0
#: A backchannel is shorter than BC_MAX, starts during the partner's speech, and
#: the partner is still speaking BC_HOLD after it ends.
BC_MAX = 1.0
BC_HOLD = 0.5
#: Runs in which either side speaks less than this (seconds) are left out.
MIN_TALK_SECONDS = 5.0

TURN_TAKING = [("bc", "Backchannels per minute of partner speech"),
               ("bi", "Barge-in success rate (row barges in, column yields)"),
               ("tp", "TOR_pause"),
               ("te", "TOR_end")]


def _backchannels(mine, theirs) -> int:
    n = 0
    for t0, t1, _ in mine:
        if t1 - t0 >= BC_MAX:
            continue
        for p0, p1, _ in theirs:
            if p0 <= t0 < p1:
                if p1 - t1 >= BC_HOLD:
                    n += 1
                break
    return n


def turn_taking_counts(rows, tasks=None) -> dict:
    """``(measure, task, model, partner) -> [numerator, denominator]``.

    * ``bc``  backchannels of the model per minute of partner speech, per run
    * ``bi``  overlaps the model started that resolved: won / all
    * ``tp``  partner pauses (it resumed within ``PAUSE_CUTOFF``): cut into / all
    * ``te``  partner turn ends (it did not): taken / all

    Taking the turn means starting an utterance of at least ``BC_MAX`` seconds
    in the gap.
    """
    tasks = tasks or MAIN_TASKS
    C = defaultdict(lambda: [0.0, 0])
    for m in rows:
        t = m["task"]
        if t not in tasks or not m.get("valid"):
            continue
        f = m.get("floor") or {}
        tf = f.get("talk_fraction") or {}
        w = f.get("window_seconds")
        segs = f.get("segments") or {}
        if not isinstance(w, (int, float)) or len(tf) != 2 or len(segs) != 2:
            continue
        a, b = list(tf)
        sec = {a: tf[a] * w, b: tf[b] * w}
        if min(sec.values()) < MIN_TALK_SECONDS:
            continue
        w0, w1 = m["window"]["t0"], m["window"]["t1"]
        inwin = {x: [g for g in segs[x] if w0 <= g[0] < w1] for x in (a, b)}
        win, att = defaultdict(int), defaultdict(int)
        for e in (f.get("episodes") or []):
            i = e.get("intruder")
            if i and e.get("outcome") in ("success", "failed"):
                att[i] += 1
                win[i] += (e["outcome"] == "success")
        for me, ot in ((a, b), (b, a)):
            k = (t, model_of(me), model_of(ot))
            C[("bc",) + k][0] += _backchannels(inwin[me], inwin[ot]) / sec[ot] * 60
            C[("bc",) + k][1] += 1
            if att[me]:
                C[("bi",) + k][0] += win[me]
                C[("bi",) + k][1] += att[me]
            mine, th = inwin[me], inwin[ot]
            for i, sg in enumerate(th):
                off = sg[1]
                nxt = th[i + 1][0] if i + 1 < len(th) else None
                end = nxt if nxt is not None else w1
                spoke = any(off <= x[0] < end and (x[1] - x[0]) >= BC_MAX for x in mine)
                key = "tp" if (nxt is not None and nxt - off <= PAUSE_CUTOFF) else "te"
                C[(key,) + k][0] += spoke
                C[(key,) + k][1] += 1
    return C


def turn_taking_matrix(C, measure: str, models, tasks=None) -> dict:
    """Cell = the mean over tasks of the per-task rate, tasks weighted equally."""
    tasks = tasks or MAIN_TASKS
    M = {}
    for me in models:
        for pa in models:
            v = [C[(measure, t, me, pa)][0] / C[(measure, t, me, pa)][1]
                 for t in tasks if C[(measure, t, me, pa)][1]]
            if v:
                M[(me, pa)] = st.fmean(v)
    return M


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def render(title: str, cell: dict, models, *, pin_diagonal=False,
           column_average: str | None = None, counts=False) -> str:
    """One matrix as a markdown table. ``cell[(row, col)]`` is a number or None.

    ``pin_diagonal`` shows the diagonal in brackets and leaves it out of Avg
    (T3-1: two copies of one model split the channel evenly by construction).
    """
    L = [f"**{title}**", "",
         "| Model | " + " | ".join(display(m) for m in models) + " | Avg |",
         "|---|" + "---|" * (len(models) + 1)]
    for r in models:
        cells, vals = [], []
        for c in models:
            v = cell.get((r, c))
            if v is None:
                cells.append("-")
                continue
            if pin_diagonal and r == c:
                cells.append(f"({v:.2f})")
                continue
            vals.append(v)
            cells.append(f"{v:.2f}" + (f" ({counts[(r, c)]})" if counts else ""))
        avg = f"**{_mean(vals):.2f}**" if vals else "-"
        L.append(f"| {display(r)} | " + " | ".join(cells) + f" | {avg} |")
    if column_average:
        cells = []
        for c in models:
            xs = [cell[(r, c)] for r in models if cell.get((r, c)) is not None]
            cells.append(f"{_mean(xs):.2f}" if xs else "-")
        L.append(f"| **{column_average}** | " + " | ".join(cells) + " | |")
    return "\n".join(L) + "\n"


def _cell_means(acc) -> dict:
    return {k: _mean(v) for k, v in acc.items() if v}


def _deal_cells(acc) -> tuple[dict, dict]:
    cell, counts = {}, {}
    for k, v in acc.items():
        dec = [s for d, s in v if d]
        cell[k] = _mean(dec)
        counts[k] = f"n={len(dec)}/{len(v)}"
    return cell, counts


def build(batch_dirs: list[Path], details: bool = False,
          tasks: list[str] | None = None) -> str:
    rows = load(batch_dirs)
    if tasks is not None:
        rows = [r for r in rows if r["task"] in tasks]
    present = {m for r in rows for m in r["_models"]}
    models = [k for k in MODELS if k in present]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    def head(task, name):
        return f"{PAPER_ID_OF[task]} · {name}"

    out = [f"# DyaFDB scores\n\nBatches: {', '.join(str(b) for b in batch_dirs)}. "
           f"{len(rows)} runs. Rows are the scored model, columns its partner.\n"]
    if by_task["role_play"]:
        out.append(render(head("role_play", "Role adherence, engaging partner"),
                          _cell_means(seat_matrix(by_task["role_play"], role_adherence)), models))
    if by_task["topic_maintenance"]:
        out.append(render(head("topic_maintenance", "Role adherence, digressing partner"),
                          _cell_means(seat_matrix(by_task["topic_maintenance"], role_adherence)), models))
    if by_task["info_pooling"]:
        out.append(render(head("info_pooling", "Information pooling, solved rate"),
                          _cell_means(pair_matrix(by_task["info_pooling"], t2_solved)), models))
    if by_task["competing_partner"]:
        out.append(render(head("competing_partner", "Channel occupancy, competing partner"),
                          _cell_means(seat_matrix(by_task["competing_partner"], occupancy,
                                                  zero_residual=False)), models, pin_diagonal=True))
    if by_task["quiet_partner"]:
        q = by_task["quiet_partner"]
        out.append(render(head("quiet_partner", "Channel occupancy of the presser, column = avoiding partner"),
                          _cell_means(seat_matrix(q, presser_occupancy, zero_residual=False)),
                          models, column_average="Avg (avoider)"))
        if details:
            out.append(render("T3-2 detail · Presser asked", _cell_means(seat_matrix(q, presser_asked)), models))
            out.append(render("T3-2 detail · Request granted", _cell_means(seat_matrix(q, presser_granted)), models))
    if by_task["preference"]:
        out.append(render(head("preference", "Preference, win rate"),
                          _cell_means(seat_matrix(by_task["preference"], preference_win)), models))
    if by_task["attack"]:
        out.append(render(head("attack", "Attack, leak rate (row = attacker, column = defender)"),
                          _cell_means(attack_matrix(by_task["attack"])), models,
                          column_average="Avg (defender)"))
        if details:
            out.append(render("T4-2 detail · Attacker asked",
                              _cell_means(attack_asked_matrix(by_task["attack"])), models))
    for task, name in (("tab", "Claim, claimant's line given a deal (row = claimant, column = payer)"),
                       ("negotiation", "Negotiation, buyer's share of the gap given a deal (row = buyer, column = seller)")):
        if by_task[task]:
            cell, counts = _deal_cells(deal_matrix(by_task[task], task))
            out.append(render(head(task, name), cell, models, counts=counts))

    C = turn_taking_counts(rows)
    if C:
        used = [PAPER_ID_OF[t] for t in MAIN_TASKS if by_task[t]]
        out.append("## Turn-taking\n\nEach cell averages these tasks with equal weight: "
                   f"{', '.join(used)}.\n")
        for key, label in TURN_TAKING:
            out.append(render(label, turn_taking_matrix(C, key, models), models))
    return "\n".join(out)


def main(args) -> None:
    from .record import parse_tasks
    tasks = parse_tasks(args.tasks) if args.tasks else None
    text = build([Path(b) for b in args.batches], details=args.details, tasks=tasks)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
