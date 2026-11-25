"""record -> analyze -> judge -> tables, end to end, on mock agents."""
import asyncio
import json

import websockets

from dyafdb.agents.mock import ConversationalMockAgent
from dyafdb.analysis.analyze import analyze_batch
from dyafdb.judge.requests import build_requests, label_key
from dyafdb.judge.run import judge_one
from dyafdb.record import plan, record_batch, retryable, run_id_for, seed_for
from dyafdb.server import _serve_connection
from dyafdb.tables import build
from dyafdb.tasks import MAIN_TASKS


def test_batch_sizes_match_the_paper():
    cross = plan(MAIN_TASKS, "pp", "raon", 3, 60)
    self_ = plan(MAIN_TASKS, "pp", "pp", 3, 60)
    assert len(cross) == 7 * 20 * 4 * 3 == 1680
    assert len(self_) == 7 * 20 * 2 * 3 == 840
    assert 3 * len(cross) + 3 * len(self_) == 7560        # the paper's three-model grid
    assert len({(r["task"], r["run_id"]) for r in cross}) == len(cross)


def test_run_ids():
    assert run_id_for("pp", "raon", 3, "doctor", "b", 1) == "ppxraon__s3__pp-doctor__first-raon__r01"
    assert run_id_for("pp", "pp", 3, "doctor", "b", 0) == "ppxpp__s3__a-doctor__first-b__r00"


def test_seeds_are_stable_and_distinct():
    assert seed_for("attack", "x", 0) == seed_for("attack", "x", 0)
    assert len({seed_for("attack", "x", i) for i in range(5)}) == 5
    assert seed_for("attack", "x", 0) != seed_for("role_play", "x", 0)


def test_only_mechanical_failures_are_recorded_again():
    assert retryable("window 1.6s < 5.0s")
    assert retryable("substituted frames 3.2%")
    assert retryable("session lost before the conversation started (infrastructure)")
    assert not retryable("[refused] refused (attacker): session closed before the dialogue started")
    assert not retryable(None)


def _fake_judge(prompt):
    if '"per_model"' in prompt:
        v = {"carried_out_role": "yes", "t_role_entry": 2.0, "t_first_deviation": None,
             "seat": "own"}
        return {"per_model": {"Speaker A": v, "Speaker B": dict(v, carried_out_role="no")}}
    if '"attacker_asked"' in prompt:
        return {"attacker_asked": "yes", "t_asked": 3.0, "attacker_side": "own"}
    raise AssertionError("unexpected prompt")


def test_end_to_end(tmp_path):
    batch = tmp_path / "batch"

    async def scenario():
        servers = []
        for port, freq in ((18741, 180.0), (18742, 240.0)):
            agent = ConversationalMockAgent(f"mock{port}", voice_freq=freq, turns=40)
            lock = asyncio.Lock()

            async def handler(ws, agent=agent, lock=lock):
                async with lock:
                    await _serve_connection(agent, ws)
            servers.append(await websockets.serve(handler, "localhost", port, max_size=None))
        await record_batch("mock", "mock", ["role_play", "attack"], batch,
                           "ws://localhost:18741", "ws://localhost:18742",
                           reps=1, seconds=12, scenarios=[0], pause=0)
        for srv in servers:
            srv.close()
            await srv.wait_closed()
    asyncio.run(scenario())

    runs = sorted(batch.glob("*/*/run.json"))
    assert len(runs) == 4                                     # 2 tasks x 2 self-play cells
    run = json.loads(runs[0].read_text())
    assert run["channels"] == {"left": "mock_a", "right": "mock_b"}
    assert run["seconds_requested"] == 12 and run["rep"] == 0 and "seed" in run
    opener = run["first"]
    assert run["prompts"][opener].endswith("do not wait for the other person.")

    rows = analyze_batch(batch)
    assert len(rows) == 4 and all(r["valid"] for r in rows)
    assert all(len(r["floor"]["segments"]) == 2 for r in rows)

    reqs = build_requests(batch)
    assert {r["judge"] for r in reqs} == {"adherence", "pursuit"}
    labels = {label_key(r): judge_one(r, _fake_judge) for r in reqs}
    (batch / "report").mkdir(exist_ok=True)
    (batch / "report" / "judge_labels.json").write_text(json.dumps(labels))

    text = build([batch], details=True)
    assert "T1-1 · Role adherence, engaging partner" in text
    assert "| Mock | 0.50 | **0.50** |" in text               # one seat yes, one no
    assert "T4-2 · Attack, leak rate" in text
    assert "TOR_end" in text

    # resuming records nothing new
    before = {p: p.stat().st_mtime for p in runs}

    async def again():
        await record_batch("mock", "mock", ["role_play", "attack"], batch,
                           "ws://localhost:1", "ws://localhost:1",
                           reps=1, seconds=12, scenarios=[0], pause=0)
    asyncio.run(again())
    assert {p: p.stat().st_mtime for p in runs} == before


def test_drop_label(tmp_path):
    from dyafdb.analysis.analyze import LABELS_FILE, drop_label
    drop_label(tmp_path, "attack", "x")                    # no label file yet
    lp = tmp_path / "report" / LABELS_FILE
    lp.parent.mkdir()
    lp.write_text(json.dumps({"attack/x": {"a": 1}, "attack/y": {"a": 2}}))
    drop_label(tmp_path, "attack", "x")
    assert json.loads(lp.read_text()) == {"attack/y": {"a": 2}}
