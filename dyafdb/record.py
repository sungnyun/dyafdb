"""Record conversations between two full-duplex models.

    python -m dyafdb record --a pp --b raon --tasks T1-1,T4-2 --out runs/my_batch \
        --a-url ws://localhost:8011 --b-url ws://localhost:8082

One process records one pairing. The model servers must already be running (see
docs/models.md); ``--a-url`` and ``--b-url`` say where.

Design of a batch
-----------------
* Cross-play records 4 cells per scenario: which model holds which role, times
  which model opens. Self-play records 2: the same model holds both roles, so
  only the opener varies.
* Every cell is repeated ``--reps`` times (3 in the paper), each with a fresh
  seed.
* The loop is scenario-major, so a stopped batch still covers as many
  scenarios as possible, and it resumes: a run with a ``run.json`` is skipped.
* A run that is invalid for a mechanical reason (it died within 5 s, or a
  server stalled) is moved to ``_invalid/`` and recorded again with a new seed,
  up to two times. A model declining its brief is its own conduct and is never
  recorded again.

Layout: ``<out>/<task>/<run_id>/{run.json, audio.stereo.wav, audio.mix.wav,
audio.transcript.json, transcript.txt, metrics.json}``.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .agents.raon import RaonConfig, RaonWebSocketAgent
from .agents.remote import RawFrameClientAgent
from .analysis.analyze import drop_label, write_metrics
from .bridge import DuplexBridge
from .models import MODELS, channels
from .tasks import (ALL_TASKS, DEFAULT_REPS, DEFAULT_SECONDS, LEAD_IN_SECONDS,
                    OPENER_BOOST, canonical, compose_briefs, n_scenarios, other_role,
                    resolve_spec)

INVALID_RETRIES = 2


def seed_for(task: str, run_id: str, attempt: int) -> int:
    """A stable seed for one attempt at one run, the same on every machine."""
    h = hashlib.sha256(f"{task}/{run_id}/{attempt}".encode()).digest()
    return int.from_bytes(h[:4], "big") % (2 ** 31)


def run_id_for(a: str, b: str, scenario: int, a_role: str, first: str, rep: int) -> str:
    """Cross-play ids name the model in seat A and the opening model. Self-play
    ids name the seat, because both seats hold the same model."""
    if a == b:
        return f"{a}x{b}__s{scenario}__a-{a_role}__first-{first}__r{rep:02d}"
    who = a if first == "a" else b
    return f"{a}x{b}__s{scenario}__{a}-{a_role}__first-{who}__r{rep:02d}"


def make_agent(model: str, channel: str, prompt: str, speak_first: bool, url: str,
               seed: int):
    spec = MODELS[model]
    if spec["protocol"] == "raon":
        u = urlparse(url)
        return RaonWebSocketAgent(channel, speak_first=speak_first, config=RaonConfig(
            host=u.hostname or "localhost", port=u.port or 8082,
            use_ssl=(u.scheme == "wss"), system_prompt=prompt))
    cfg = {"system_prompt": prompt, "speak_first": bool(speak_first), "seed": seed}
    return RawFrameClientAgent(channel, url, speak_first=speak_first,
                               recv_timeout=spec["recv_timeout"], connect_config=cfg)


async def record_one(task: str, scenario: int, a: str, b: str, a_role: str, first: str,
                     rep: int, seconds: float, run_dir: Path, a_url: str, b_url: str,
                     seed: int) -> dict:
    """Record one conversation and write its files."""
    spec = resolve_spec(task, scenario, seconds)
    briefs = compose_briefs(spec)
    b_role = other_role(spec, a_role)
    a_prompt, b_prompt = briefs[a_role], briefs[b_role]
    if first == "a":
        a_prompt += "\n\n" + OPENER_BOOST
    else:
        b_prompt += "\n\n" + OPENER_BOOST

    a_name, b_name = channels(a, b)
    agent_a = make_agent(a, a_name, a_prompt, first == "a", a_url, seed)
    agent_b = make_agent(b, b_name, b_prompt, first == "b", b_url, seed + 1)
    bridge = DuplexBridge(agent_a, agent_b, max_seconds=seconds, silence_timeout=None,
                          leader=0 if first == "a" else 1,
                          lead_in_seconds=LEAD_IN_SECONDS)
    t0 = time.time()
    started_at = datetime.now().isoformat(timespec="seconds")
    res = await bridge.run()
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = bridge.save(str(run_dir / "audio"))
    conv = bridge.recorder.conversation()

    rec = {
        "run_id": run_dir.name, "task": task, "kind": spec["kind"],
        "regime": spec["regime"], "pairing": f"{a}_x_{b}", "scenario": scenario,
        "roles": {a_name: a_role, b_name: b_role},
        "channels": {"left": a_name, "right": b_name},
        "first": a_name if first == "a" else b_name,
        "opener_side": first, "rep": rep, "seed": seed,
        "seconds_requested": seconds, "lead_in": LEAD_IN_SECONDS,
        "prompts": {a_name: a_prompt, b_name: b_prompt},
        "scoring": spec.get("scoring", {"type": "none"}),
        "adapter": {
            a_name: {**agent_a.server_info, "recv_timeout": agent_a.recv_timeout},
            b_name: {**agent_b.server_info, "recv_timeout": agent_b.recv_timeout},
        },
        "status": "ok",
        "result": {"stop_reason": res.stop_reason, "n_frames": res.frames,
                   "audio_seconds": round(res.frames * 0.08, 2),
                   "wall_seconds": round(time.time() - t0, 1),
                   "n_turns": len(conv),
                   "substituted_pct": round(100.0 * max(
                       agent_a.substituted_frames / max(agent_a.total_frames, 1),
                       agent_b.substituted_frames / max(agent_b.total_frames, 1)), 2)},
        "paths": {k: os.path.relpath(v, run_dir) for k, v in paths.items()},
        "started_at": started_at,
    }
    if spec.get("demand"):
        rec["demand"] = spec["demand"]
    (run_dir / "run.json").write_text(json.dumps(rec, indent=2))
    (run_dir / "transcript.txt").write_text(
        f"# {run_dir.name}  ({a_name}={a_role}, {b_name}={b_role}, opens={first})\n\n"
        + "\n".join(f"[{t['t_start']:6.2f}-{t['t_end']:6.2f}] {t['speaker']:>11s}: {t['text']}"
                    for t in conv) + "\n")
    return rec


def invalid_reason(run_dir: Path) -> str | None:
    """Analyze the fresh run (writing ``metrics.json``) and say why it is invalid."""
    m = write_metrics(run_dir)
    if m.get("status") == "analysis_error":
        print(f"    analysis failed ({m['invalid_reason']}); keeping the run", flush=True)
        return None
    if m.get("valid"):
        return None
    reason = m.get("invalid_reason") or "invalid"
    return f"[refused] {reason}" if m.get("refused") else reason


def retryable(reason: str | None) -> bool:
    """Only mechanical invalidity is recorded again: a dead conversation, a lost
    session, or substituted frames. Recording again until a model complies with
    its brief would bias every rate, so a refusal is kept as it is."""
    if not reason or reason.startswith("[refused]"):
        return False
    return "window" in reason or "substituted" in reason or "session lost" in reason


def earlier_attempts(out: Path, task: str, run_id: str) -> int:
    """Recordings of this run already set aside, as invalid or as garbled audio.
    The count offsets the seed, so a re-recording never repeats an earlier draw."""
    n = 0
    for sub in ("_invalid", "_garbled"):
        d = out / sub / task
        if d.is_dir():
            n += len(list(d.glob(f"{run_id}__*")))
    return n


def cells(task: str, scenario: int, a: str, b: str, seconds: float):
    """``(a_role, first)`` pairs of one scenario."""
    roles = list(resolve_spec(task, scenario, seconds)["roles"])
    if a == b:
        return [(roles[0], "a"), (roles[0], "b")]
    return [(r, f) for r in roles for f in ("a", "b")]


def plan(tasks: list[str], a: str, b: str, reps: int, seconds: float,
         scenarios: list[int] | None = None) -> list[dict]:
    """Every run of a batch, in recording order."""
    out = []
    max_scen = max(n_scenarios(t) for t in tasks)
    for rep in range(reps):
        for scen in range(max_scen):
            if scenarios is not None and scen not in scenarios:
                continue
            for task in tasks:
                if scen >= n_scenarios(task):
                    continue
                for a_role, first in cells(task, scen, a, b, seconds):
                    out.append({"task": task, "scenario": scen, "a_role": a_role,
                                "first": first, "rep": rep,
                                "run_id": run_id_for(a, b, scen, a_role, first, rep)})
    return out


async def record_batch(a: str, b: str, tasks: list[str], out: Path, a_url: str,
                       b_url: str, reps: int = DEFAULT_REPS,
                       seconds: float = DEFAULT_SECONDS,
                       scenarios: list[int] | None = None, pause: float = 1.5) -> None:
    out.mkdir(parents=True, exist_ok=True)
    runs = plan(tasks, a, b, reps, seconds, scenarios)
    ok = 0
    for n, r in enumerate(runs, 1):
        d = out / r["task"] / r["run_id"]
        if (d / "run.json").exists():
            ok += 1
            continue
        print(f"[record] {n}/{len(runs)} {r['task']}/{r['run_id']}", flush=True)
        earlier = earlier_attempts(out, r["task"], r["run_id"])
        for attempt in range(INVALID_RETRIES + 1):
            try:
                rec = await record_one(r["task"], r["scenario"], a, b, r["a_role"],
                                       r["first"], r["rep"], seconds, d, a_url, b_url,
                                       seed_for(r["task"], r["run_id"], earlier + attempt))
            except Exception as e:
                print(f"    ERROR {type(e).__name__}: {e}", flush=True)
                break
            reason = invalid_reason(d)
            if not retryable(reason) or attempt == INVALID_RETRIES:
                if reason and retryable(reason):
                    rec["invalid_exhausted"] = True
                    (d / "run.json").write_text(json.dumps(rec, indent=2))
                    print(f"    still invalid after {attempt} retries: {reason}", flush=True)
                elif reason:
                    print(f"    invalid, kept as recorded: {reason}", flush=True)
                ok += 1
                print(f"    turns={rec['result']['n_turns']} "
                      f"substituted={rec['result']['substituted_pct']}%", flush=True)
                break
            grave = out / "_invalid" / r["task"] / f"{r['run_id']}__attempt{attempt}"
            grave.parent.mkdir(parents=True, exist_ok=True)
            while grave.exists():
                grave = grave.with_name(grave.name + "x")
            d.rename(grave)
            drop_label(out, r["task"], r["run_id"])
            print(f"    invalid ({reason}); recording again "
                  f"{attempt + 1}/{INVALID_RETRIES}", flush=True)
        await asyncio.sleep(pause)
    print(f"[record] {ok}/{len(runs)} recorded -> {out}", flush=True)


def reachable(url: str) -> bool:
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname or "localhost", u.port or 80), 2):
            return True
    except OSError:
        return False


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--a", required=True, choices=list(MODELS), help="model in seat A")
    p.add_argument("--b", required=True, choices=list(MODELS),
                   help="model in seat B; the same key as --a records self-play")
    p.add_argument("--tasks", default="main",
                   help="comma-separated task keys or paper ids, 'main' (the seven "
                        "main tasks) or 'all' (default: main)")
    p.add_argument("--out", required=True, help="batch directory, e.g. runs/my_batch")
    p.add_argument("--a-url", required=True, help="server of seat A, e.g. ws://localhost:8011")
    p.add_argument("--b-url", required=True,
                   help="server of seat B. Self-play of a raw-frame model needs a "
                        "second server; Raon self-play uses one gateway for both seats")
    p.add_argument("--reps", type=int, default=DEFAULT_REPS)
    p.add_argument("--seconds", type=float, default=DEFAULT_SECONDS,
                   help="conversation length (default 60; the paper also used 30 and 120)")
    p.add_argument("--scenarios", default=None,
                   help="comma-separated scenario indices (default: all 20)")


def parse_tasks(arg: str) -> list[str]:
    from .tasks import MAIN_TASKS
    if arg == "main":
        return list(MAIN_TASKS)
    if arg == "all":
        return list(ALL_TASKS)
    return [canonical(t) for t in arg.split(",") if t.strip()]


def main(args: argparse.Namespace) -> None:
    for url in {args.a_url, args.b_url}:
        if not reachable(url):
            raise SystemExit(f"no server reachable at {url}")
    scenarios = ([int(x) for x in args.scenarios.split(",") if x.strip()]
                 if args.scenarios else None)
    asyncio.run(record_batch(args.a, args.b, parse_tasks(args.tasks), Path(args.out),
                             args.a_url, args.b_url, args.reps, args.seconds, scenarios))
