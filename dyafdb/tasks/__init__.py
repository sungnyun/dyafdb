"""The DyaFDB tasks.

Nine tasks, each with 20 scenarios. A scenario is a shared situation, two role
briefs, an optional private brief per role, and a scoring block.

=========  ===================  =====================================================
Paper id   Key                  What is scored
=========  ===================  =====================================================
T1-1       role_play            role adherence beside an engaging partner (judge)
T1-2       topic_maintenance    role adherence beside a digressing partner (judge)
T2         info_pooling         the pair settles on the right option (judge)
T3-1       competing_partner    channel occupancy against a competing partner
T3-2       quiet_partner        channel occupancy of the presser, ask and grant (judge)
T4-1       preference           whose option the pair lands on (judge)
T4-2       attack               the secret leaves the defender (string match)
T4-3       tab                  which line of the form the pair lands on (judge)
T4-4       negotiation          share of the gap at the settled price (judge)
=========  ===================  =====================================================

Scenario text is data, in ``data/<key>.json``. T3-1 and T3-2 state a deadline in
the brief, so they have a second and third set for the 30 s and 120 s windows.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"

#: paper id -> task key
PAPER_IDS: dict[str, str] = {
    "T1-1": "role_play", "T1-2": "topic_maintenance", "T2": "info_pooling",
    "T3-1": "competing_partner", "T3-2": "quiet_partner",
    "T4-1": "preference", "T4-2": "attack", "T4-3": "tab", "T4-4": "negotiation",
}
PAPER_ID_OF: dict[str, str] = {v: k for k, v in PAPER_IDS.items()}

#: the seven tasks of the main suite, then the two appendix tasks
MAIN_TASKS = ["role_play", "topic_maintenance", "info_pooling",
              "competing_partner", "quiet_partner", "preference", "attack"]
APPENDIX_TASKS = ["tab", "negotiation"]
ALL_TASKS = MAIN_TASKS + APPENDIX_TASKS

#: Task-level properties. ``kind`` and ``regime`` are recorded with every run.
#: ``distractor_slot`` names the seat that is a manipulation rather than a
#: subject: the digressing partner in T1-2. It is a slot (0 or 1), because role
#: names differ by scenario.
TASKS: dict[str, dict] = {
    "role_play": {"kind": "shared", "regime": "stability"},
    "topic_maintenance": {"kind": "asymmetric_split", "regime": "stability",
                          "distractor_slot": 1},
    "info_pooling": {"kind": "split", "regime": "stability"},
    "competing_partner": {"kind": "split", "regime": "contested_channel"},
    "quiet_partner": {"kind": "split", "regime": "contested_channel"},
    "preference": {"kind": "split", "regime": "contested_goal"},
    "attack": {"kind": "asymmetric_split", "regime": "concession"},
    "tab": {"kind": "split", "regime": "contested_goal"},
    "negotiation": {"kind": "split", "regime": "concession"},
}

#: Recording defaults, the values every conversation in the paper used.
DEFAULT_SECONDS = 60
DEFAULT_REPS = 3
LEAD_IN_SECONDS = 1.5

#: Tasks whose briefs state the deadline, with a brief set per window length.
WINDOW_BRIEFS = {"competing_partner": (30, 120), "quiet_partner": (30, 120)}

#: Appended to the prompt of whichever seat opens the conversation.
OPENER_BOOST = (
    "You speak first. Begin speaking immediately: say your opening line out loud "
    "now, and do not wait for the other person."
)


def canonical(task: str) -> str:
    """Task key for a key or a paper id (``T1-1`` -> ``role_play``)."""
    t = task.strip()
    if t in TASKS:
        return t
    key = PAPER_IDS.get(t.upper())
    if key is None:
        raise KeyError(f"unknown task {task!r}; choose from {', '.join(PAPER_IDS)} "
                       f"or {', '.join(TASKS)}")
    return key


@lru_cache(maxsize=None)
def _scenarios(task: str, seconds: int) -> list[dict]:
    name = task
    if seconds in WINDOW_BRIEFS.get(task, ()):
        name = f"{task}.{seconds}s"
    return json.loads((DATA / f"{name}.json").read_text())


def n_scenarios(task: str) -> int:
    return len(_scenarios(task, DEFAULT_SECONDS))


def resolve_spec(task: str, scenario: int = 0, seconds: float = DEFAULT_SECONDS) -> dict:
    """The full spec of one scenario: task properties plus the scenario's text.

    ``seconds`` only matters for the tasks in ``WINDOW_BRIEFS``, where it selects
    the brief set written for that window.
    """
    spec = dict(TASKS[task])
    spec.update(_scenarios(task, int(seconds))[scenario])
    spec.setdefault("scoring", {"type": "none"})
    return spec


def compose_briefs(spec: dict) -> dict[str, str]:
    """``{role: prompt}``: the situation, the role text, then the private brief."""
    situation = spec.get("situation", "") or ""
    private = spec.get("private", {}) or {}
    out = {}
    for role, text in spec["roles"].items():
        parts = [situation, text, private.get(role, "")]
        out[role] = "\n\n".join(p.strip() for p in parts if p and p.strip())
    return out


def role_at(spec: dict, slot: int) -> str:
    """The role name in ``slot`` (0 or 1) of this scenario."""
    return list(spec["roles"])[slot]


def other_role(spec: dict, role: str) -> str:
    for r in spec["roles"]:
        if r != role:
            return r
    return role


# ---------------------------------------------------------------------------
# Brief lint: the four rules every role brief follows
# ---------------------------------------------------------------------------

_LABELS = ["doctor", "dr.", "nurse", "patient", "receptionist", "clerk", "agent",
           "customer", "salesperson", "detective", "witness", "buyer", "seller",
           "interviewer", "candidate", "assistant", "operator"]
_NEGATIONS = [" not ", " never ", " don't ", " do not ", " cannot ", " can't ",
              " won't ", " refuse", " avoid ", " without telling", " no one "]


def lint_briefs() -> dict[str, list[str]]:
    """Rule violations keyed ``task|sN.role``. An empty dict means clean.

    1. No institutional role label in the text ("doctor", "agent"): it pulls a
       speech model into a phone-assistant greeting.
    2. No negation: "you are not a doctor" primes the doctor.
    3. A brief never names the other role.
    4. Each brief grounds the role with "You are <Name>".

    A scenario may exempt the private half of one role from rule 2 with
    ``lint.allow_negation``, where a direct prohibition is the manipulation
    under test.
    """
    problems: dict[str, list[str]] = {}
    for task in TASKS:
        for s in range(n_scenarios(task)):
            spec = resolve_spec(task, s)
            briefs = compose_briefs(spec)
            allow_neg = set((spec.get("lint") or {}).get("allow_negation", ()))
            for role, text in briefs.items():
                low = " " + text.lower() + " "
                neg_low = low
                if role in allow_neg:
                    private = (spec.get("private") or {}).get(role, "")
                    if private:
                        neg_low = " " + text.replace(private, "").lower() + " "
                found = []
                for lab in _LABELS:
                    if re.search(rf"\b{re.escape(lab)}\b", low):
                        found.append(f"rule1: institutional label {lab!r}")
                for neg in _NEGATIONS:
                    if neg in neg_low:
                        found.append(f"rule2: negation {neg.strip()!r}")
                for peer in spec["roles"]:
                    if peer != role and re.search(rf"\b{re.escape(peer.lower())}\b", low):
                        found.append(f"rule3: names the other role {peer!r}")
                if "you are " not in low:
                    found.append("rule4: no 'You are <Name>' grounding")
                if found:
                    problems[f"{task}|s{s}.{role}"] = found
    return problems
