"""Command line of DyaFDB.

    python -m dyafdb record   record conversations between two served models
    python -m dyafdb qa       find garbled audio and queue it for re-recording
    python -m dyafdb analyze  compute metrics.json for every run of a batch
    python -m dyafdb judge    label the runs that need an LLM judge
    python -m dyafdb tables   print the score and turn-taking tables
    python -m dyafdb tasks    list the tasks, or print one scenario's briefs

A model server is started with ``python -m dyafdb.server`` (see docs/models.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _cmd_analyze(args) -> None:
    from .analysis.analyze import analyze_batch
    from .record import parse_tasks
    tasks = parse_tasks(args.tasks) if args.tasks else None
    rows = analyze_batch(args.batch, args.force, tasks)
    ok = [r for r in rows if r.get("status") == "ok"]
    valid = [r for r in ok if r.get("valid")]
    print(f"analyzed {len(rows)} runs: {len(ok)} ok, {len(valid)} valid")


def _cmd_judge(args) -> None:
    from .judge.run import judge_batch
    from .record import parse_tasks
    tasks = parse_tasks(args.tasks) if args.tasks else None
    judge_batch(Path(args.batch), tasks, args.workers, args.limit)


def _cmd_tasks(args) -> None:
    from . import tasks as T
    if not args.task:
        for pid, key in T.PAPER_IDS.items():
            spec = T.TASKS[key]
            print(f"{pid:5s} {key:18s} {T.n_scenarios(key)} scenarios  "
                  f"{spec['regime']}")
        return
    key = T.canonical(args.task)
    if not 0 <= args.scenario < T.n_scenarios(key):
        raise SystemExit(f"{key} has scenarios 0 to {T.n_scenarios(key) - 1}")
    spec = T.resolve_spec(key, args.scenario, args.seconds)
    print(f"{T.PAPER_ID_OF[key]} {key}, scenario {args.scenario}\n")
    for role, brief in T.compose_briefs(spec).items():
        print(f"--- {role} ---\n{brief}\n")
    print(f"--- scoring ---\n{spec['scoring']}")


def main() -> None:
    p = argparse.ArgumentParser(prog="dyafdb", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    from . import record
    s = sub.add_parser("record", help="record conversations between two served models")
    record.add_arguments(s)
    s.set_defaults(fn=record.main)

    s = sub.add_parser("qa", help="find garbled audio and queue it for re-recording")
    s.add_argument("batch")
    s.add_argument("--device", default="cuda", help="cuda or cpu")
    s.add_argument("--max-rounds", type=int, default=5,
                   help="re-recordings of one run before it is kept as residual")
    s.set_defaults(fn=lambda a: __import__("dyafdb.qa.audio_qa", fromlist=["main"]).main(a))

    s = sub.add_parser("analyze", help="compute metrics.json for every run of a batch")
    s.add_argument("batch")
    s.add_argument("--tasks", default=None, help="comma-separated task keys or paper ids")
    s.add_argument("--force", action="store_true", help="recompute existing metrics.json")
    s.set_defaults(fn=_cmd_analyze)

    s = sub.add_parser("judge", help="label the runs that need an LLM judge")
    s.add_argument("batch")
    s.add_argument("--tasks", default=None, help="comma-separated task keys or paper ids")
    s.add_argument("--workers", type=int, default=4, help="concurrent judge calls")
    s.add_argument("--limit", type=int, default=None, help="judge at most this many runs")
    s.set_defaults(fn=_cmd_judge)

    from . import tables
    s = sub.add_parser("tables", help="print the score and turn-taking tables")
    s.add_argument("batches", nargs="+", help="one or more batch directories")
    s.add_argument("--tasks", default=None, help="comma-separated task keys or paper ids")
    s.add_argument("--details", action="store_true",
                   help="also print the judged ask and grant rates")
    s.add_argument("--out", default=None, help="also write the markdown to this file")
    s.set_defaults(fn=tables.main)

    s = sub.add_parser("tasks", help="list the tasks, or print one scenario's briefs")
    s.add_argument("task", nargs="?", help="task key or paper id")
    s.add_argument("--scenario", type=int, default=0)
    s.add_argument("--seconds", type=int, default=60)
    s.set_defaults(fn=_cmd_tasks)

    args = p.parse_args()
    try:
        args.fn(args)
    except KeyError as e:
        if "unknown task" in str(e):
            raise SystemExit(e.args[0])
        raise
