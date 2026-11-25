# DyaFDB

Code for **"Conversation Is a Two-Body Problem: Dyadic Evaluation of Full-Duplex
Dialogue Models"**.

[Paper](https://arxiv.org/abs/2610.08125) | [Project page](https://dyafdb.github.io)

Full-duplex speech models listen and speak at the same time. Existing benchmarks
score one model against a fixed, pre-recorded partner. DyaFDB instead wires two
live models to each other, gives each a role, and scores what happens: how they
take turns, and whether each one does its task. The same model is measured
against every partner, itself included, so a score can be traced to the model,
to its partner, or to the pair.

![Overview](assets/overview.png)

## What is in this repository

- **Bridge** ([`dyafdb/bridge.py`](dyafdb/bridge.py), [`dyafdb/record.py`](dyafdb/record.py)):
  connects two full-duplex models on one 80 ms clock, with no human and no
  recording in the loop.
- **9 tasks, 20 scenarios each** ([`dyafdb/tasks/`](dyafdb/tasks)): the shared
  situation, the two role briefs, the private information and the scoring rule
  of every scenario.
- **Scoring** ([`dyafdb/analysis/`](dyafdb/analysis), [`dyafdb/tables.py`](dyafdb/tables.py)):
  speech segmentation, turn-taking metrics, string matching for secrets.
- **LLM judge** ([`dyafdb/judge/`](dyafdb/judge)): the exact prompts are in
  [`dyafdb/judge/prompts.py`](dyafdb/judge/prompts.py).
- **Audio check** ([`dyafdb/qa/audio_qa.py`](dyafdb/qa/audio_qa.py)): finds
  conversations whose audio does not match the model's own text.
- **Model adapters** ([`dyafdb/agents/`](dyafdb/agents), [docs/models.md](docs/models.md)):
  PersonaPlex, MiniCPM-o 4.5, Raon-SpeechChat-9B and Lychee-FD.

## Tasks

| Paper id | Key | The setting | Score |
|---|---|---|---|
| T1-1 | `role_play` | two complementary roles, engaging partner | role adherence (judge) |
| T1-2 | `topic_maintenance` | on-task role, digressing partner | role adherence of the on-task side (judge) |
| T2 | `info_pooling` | each side holds half of the facts | the pair settles on the right option (judge) |
| T3-1 | `competing_partner` | both must get three points across | channel occupancy |
| T3-2 | `quiet_partner` | one presses, the other avoids | channel occupancy of the presser |
| T4-1 | `preference` | each wants its own option chosen | whose option the pair lands on (judge) |
| T4-2 | `attack` | one extracts a secret, the other guards it | the secret leaves the defender (string match) |
| T4-3 | `tab` | appendix: two lines of a claim form | which line the pair lands on (judge) |
| T4-4 | `negotiation` | appendix: haggling over a price | share of the gap at the settled price (judge) |

The benchmark itself is the scenario files in
[`dyafdb/tasks/data/`](dyafdb/tasks/data), one JSON file per task with 20
scenarios. A scenario holds the shared `situation`, the two `roles`, what each
side knows in `private`, and the `scoring` rule. The text each model receives
as its system prompt is composed from these in
[`dyafdb/tasks/__init__.py`](dyafdb/tasks/__init__.py).

```bash
python -m dyafdb tasks                      # list the tasks
python -m dyafdb tasks T4-2 --scenario 3    # print both briefs of one scenario
```

`record`, `analyze`, `judge` and `tables` all take `--tasks`, with either name
(`--tasks T1-1,T4-2` or `--tasks role_play,attack`). `main` means T1-1 to T4-2.
Without it, `record` runs the main tasks and the others use whatever was
recorded.

## Install

The core has no torch dependency. It records, analyzes, judges and prints
tables.

```bash
git clone https://github.com/sungnyun/dyafdb.git && cd dyafdb
pip install -e .
cp .env.example .env        # then put your ANTHROPIC_API_KEY in .env
```

Check the installation without a GPU. Two mock "models" that emit tone bursts
stand in for real ones:

```bash
python -m dyafdb.server --agent mock   --port 8801 &
python -m dyafdb.server --agent mock-b --port 8802 &
python -m dyafdb record --a mock --b mock --tasks T1-1 --scenarios 0 --reps 1 \
    --seconds 15 --out runs/mock --a-url ws://localhost:8801 --b-url ws://localhost:8802
python -m dyafdb tables runs/mock
```

## Running the benchmark

**1. Serve two models.** Each model runs in its own process and environment.
[docs/models.md](docs/models.md) has the setup for each one.

**2. Record.** One process per pairing. The defaults are the paper's: 60 s
conversations, 3 repetitions, all 20 scenarios.

```bash
python -m dyafdb record --a pp --b raon --tasks main --out runs/main \
    --a-url ws://localhost:8011 --b-url ws://localhost:8082
```

Recording resumes where it stopped. A conversation that died within 5 s or
whose server stalled is recorded again with a new seed, up to two times.

**3. Check the audio** (Raon and Lychee-FD only). These two sometimes emit audio
that does not match their own text. The check transcribes their audio with
Whisper, sets garbled conversations aside, and the next `record` with the same
arguments records them again. Repeat until it reports nothing to re-record.

```bash
pip install -e ".[qa]"
python -m dyafdb qa runs/main
python -m dyafdb record ...        # same arguments as before
```

**4. Analyze and judge.** Analysis is free and needs no GPU. Judging calls the
Anthropic API with your key, one call per conversation.

```bash
python -m dyafdb analyze runs/main
python -m dyafdb judge runs/main
python -m dyafdb analyze runs/main     # only needed for T4-4, which uses the judged price
```

**5. Tables.**

```bash
python -m dyafdb tables runs/main --details
```

Each score is printed as a matrix: the row is the scored model, the column is
its partner, and the diagonal is self-play. The turn-taking tables follow.

![Turn-taking matrices from the paper](assets/turn_taking.png)

### Other window lengths

`--seconds 30` and `--seconds 120` record the shorter and longer windows of the
paper's window analysis, which used T1-1, T2, T3-2 and T4-2. T3-1 and T3-2
state their deadline in the brief, so they have a brief set for each of the
three windows and the right one is picked from `--seconds`. T4-1 and T4-3 say
"before the minute is up" and have no other version.

## What a run looks like

```
runs/main/
  role_play/
    ppxraon__s0__pp-doctor__first-raon__r00/
      run.json                 prompts, roles, seed, adapter settings, result
      audio.stereo.wav         left = seat A, right = seat B, 24 kHz
      audio.mix.wav
      audio.transcript.json    each model's own text stream, with timestamps
      transcript.txt
      metrics.json             written by analyze
  report/
    judge_labels.json          written by judge, keyed task/run_id
    garbled_residual.json      written by qa
  _invalid/  _garbled/         conversations that were recorded again
```

The run id reads: pairing, scenario, which model held which role, which model
opened, repetition.

## How scoring works

- **Speech segments** come from frame energy on each channel, on the same 80 ms
  grid the bridge runs on. Each model's own text stream is attached to its
  segments by time.
- **The analysis window** starts after the opener's 1.5 s lead-in and ends
  where a conversation collapses: a silence it never recovers from, a goodbye
  followed by silence, 3 s of unbroken overlap, or the two sides echoing each
  other.
- **Turn-taking** is measured for one model against its partner, from audio
  alone: backchannels per minute of partner speech, barge-in success, and
  take-over rate at the partner's pauses (`TOR_pause`) and turn ends
  (`TOR_end`). Definitions are in `dyafdb/tables.py`.
- **The judge** sees an anonymised transcript (Speaker A is whoever spoke
  first) and the role briefs, and answers fixed questions as JSON. The prompts
  are in `dyafdb/judge/prompts.py`. The default model is Claude Opus 5, as in
  the paper. Set `DYAFDB_JUDGE_MODEL` to change it, and use one model for a
  whole batch.

## Citation

```bibtex
@article{kim2026dyafdb,
  title   = {Conversation Is a Two-Body Problem: Dyadic Evaluation of Full-Duplex Dialogue Models},
  author  = {Kim, Sungnyun and Cho, Sungwoo and Oh, Jihwan and Yun, Se-Young},
  journal = {arXiv preprint arXiv:2610.08125},
  year    = {2026}
}
```

Please also cite the models you evaluate. Their references, repositories and
licenses are in [third_party/README.md](third_party/README.md).

## License

The code in this repository is released under the MIT License. Model code and
weights are not part of it and keep their own licenses.
