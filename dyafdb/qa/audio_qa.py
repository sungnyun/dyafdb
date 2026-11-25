"""Find conversations whose audio diverged from the model's own text.

    python -m dyafdb qa runs/my_batch [--device cuda]

Raon, and Lychee-FD more often, sometimes emit fluent audio that does not match
the text they produced. The transcript then reads as a coherent conversation
while the partner was answering something else, so the run cannot be scored.

The check runs outside recording and scoring. For every seat of a checked
model, the audio is transcribed with Whisper and compared with the model's text
stream by the share of the text's words (longer than three characters) that
appear in the transcription:

1. Screen the first 28 s against the text of the same 28 s. A share of 0.2 or
   more passes.
2. Otherwise transcribe the whole recording. A share below 0.25 confirms the
   run as garbled.

A garbled run is moved to ``<batch>/_garbled/`` so that the next
``dyafdb record`` with the same arguments records it again with a new seed.
After ``--max-rounds`` re-recordings (5 in the paper) a run that is still
garbled stays in place and is listed in ``report/garbled_residual.json``, which
``dyafdb tables`` reads.

Needs the ``qa`` extra: ``pip install -e ".[qa]"``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import wave
from pathlib import Path

import numpy as np

from ..analysis.analyze import drop_label
from ..models import MODELS, model_of

#: Hugging Face id or a local folder. DYAFDB_WHISPER overrides it, for machines
#: without network access.
WHISPER = os.environ.get("DYAFDB_WHISPER", "openai/whisper-base.en")
SCREEN_SECONDS = 28
SCREEN_THRESHOLD = 0.2
CONFIRM_THRESHOLD = 0.25
MIN_REFERENCE_WORDS = 5
RESIDUAL_FILE = "garbled_residual.json"


def words(s: str) -> set[str]:
    return set(w for w in re.sub(r"[^a-z0-9 ]", "", s.lower()).split() if len(w) > 3)


class Transcriber:
    def __init__(self, device: str = "cuda", model: str = WHISPER) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device
        self.proc = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model).to(device).eval()

    def __call__(self, x16: np.ndarray) -> str:
        feats = self.proc(x16, sampling_rate=16000,
                          return_tensors="pt").input_features.to(self.device)
        with self.torch.no_grad():
            ids = self.model.generate(feats, max_new_tokens=180)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0]


def checked_seats(run_dir: Path) -> list[tuple[np.ndarray, set[str], set[str]]]:
    """``(audio at 16 kHz, text words, text words of the screened prefix)`` for
    each seat held by a model with ``audio_qa`` set."""
    import scipy.signal as ss
    tj = json.loads((run_dir / "audio.transcript.json").read_text())
    sides = [s for s in ("left", "right")
             if MODELS.get(model_of(tj[s]), {}).get("audio_qa")]
    if not sides:
        return []
    w = wave.open(str(run_dir / "audio.stereo.wav"))
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
    out = []
    for side in sides:
        mono = a[:, 0 if side == "left" else 1].astype(np.float32) / 32768.0
        x = ss.resample_poly(mono, 16000, w.getframerate()).astype(np.float32)
        mine = [t for t in tj["turns"] if t["speaker"] == tj[side]]
        ref = words("".join(t["text"] for t in mine))
        ref_prefix = words("".join(t["text"] for t in mine
                                   if float(t.get("t", 0.0)) < SCREEN_SECONDS))
        if len(ref) >= MIN_REFERENCE_WORDS:
            out.append((x, ref, ref_prefix))
    return out


def overlap(asr, x: np.ndarray, ref: set[str], full: bool) -> float:
    """Share of ``ref`` found in the transcription of ``x`` (its first chunk, or
    all of it in ``SCREEN_SECONDS`` chunks)."""
    texts = []
    upto = len(x) if full else 16000 * SCREEN_SECONDS
    for s0 in range(0, upto, 16000 * SCREEN_SECONDS):
        seg = x[s0:s0 + 16000 * SCREEN_SECONDS]
        if len(seg) < 16000 or np.abs(seg).max() < 5e-3:
            continue
        texts.append(asr(seg))
    return len(words(" ".join(texts)) & ref) / len(ref)


def check_run(asr, run_dir: Path) -> float | None:
    """The worst confirmed overlap of a garbled run, or None when the run passes."""
    worst = None
    for x, ref, ref_prefix in checked_seats(run_dir):
        # too little speech in the prefix to screen on: go straight to the full pass
        if (len(ref_prefix) >= MIN_REFERENCE_WORDS
                and overlap(asr, x, ref_prefix, full=False) >= SCREEN_THRESHOLD):
            continue
        ov = overlap(asr, x, ref, full=True)
        if ov < CONFIRM_THRESHOLD:
            worst = ov if worst is None else min(worst, ov)
    return worst


def previous_rounds(batch: Path, task: str, run_id: str) -> int:
    """How many times this run was already set aside as garbled."""
    d = batch / "_garbled" / task
    return len(list(d.glob(f"{run_id}__round*"))) if d.is_dir() else 0


def qa_batch(batch: Path, device: str = "cuda", max_rounds: int = 5) -> dict:
    asr = None
    report = batch / "report"
    report.mkdir(exist_ok=True)
    rp = report / RESIDUAL_FILE
    residual = set(json.loads(rp.read_text())) if rp.exists() else set()
    checked = moved = 0
    for rj in sorted(batch.glob("*/*/run.json")):
        d, task = rj.parent, rj.parts[-3]
        if task.startswith("_") or task == "report" or (d / "qa.json").exists():
            continue
        run = json.loads(rj.read_text())
        ch = run.get("channels", {})
        if not any(MODELS.get(model_of(c), {}).get("audio_qa") for c in ch.values()):
            continue
        if not (d / "audio.stereo.wav").exists():
            continue
        if asr is None:
            asr = Transcriber(device)
        checked += 1
        try:
            worst = check_run(asr, d)
        except Exception as e:
            print(f"SKIP {task}/{d.name}: {type(e).__name__}: {e}", flush=True)
            continue
        key = f"{task}/{d.name}"
        if worst is None:
            (d / "qa.json").write_text(json.dumps({"garbled": False}))
            residual.discard(key)
            continue
        rounds = previous_rounds(batch, task, d.name)
        if rounds >= max_rounds:
            (d / "qa.json").write_text(json.dumps({"garbled": True, "overlap": round(worst, 3),
                                                   "rounds": rounds}))
            residual.add(key)
            print(f"RESIDUAL {worst:.2f} {key} (garbled after {rounds} re-recordings)",
                  flush=True)
            continue
        grave = batch / "_garbled" / task / f"{d.name}__round{rounds}"
        grave.parent.mkdir(parents=True, exist_ok=True)
        d.rename(grave)
        drop_label(batch, task, d.name)
        moved += 1
        print(f"GARBLED {worst:.2f} {key} -> record again", flush=True)
    rp.write_text(json.dumps(sorted(residual), indent=1))
    print(f"[qa] checked={checked} to re-record={moved} residual={len(residual)}", flush=True)
    return {"checked": checked, "moved": moved, "residual": sorted(residual)}


def main(args: argparse.Namespace) -> None:
    qa_batch(Path(args.batch), args.device, args.max_rounds)
