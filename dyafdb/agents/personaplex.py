"""PersonaPlex full-duplex agent (in-process, Moshi/Mimi backend).

This adapter is a streaming port of PersonaPlex's own
``moshi/moshi/offline.py`` reference loop. Per 80 ms tick it runs what
offline.py runs per frame::

    codes  = mimi.encode(heard_frame)          # [1, 8, 1]   Mimi codes of what it hears
    tokens = lm_gen.step(codes)                # [1, 9, 1] or None  (ch0=text, ch1..8=audio)
    pcm    = mimi.decode(tokens[:, 1:9])       # [1, 1, 1920]  what it speaks
    other_mimi.decode(tokens[:, 1:9])          # keep the mirror decoder's state primed
    text   = id_to_piece(tokens[0,0,0])        # text token (skip EPAD=0 / PAD=3)

Setup mirrors offline.run_inference():
  * two Mimi instances (``mimi`` encodes input + decodes output, ``other_mimi``
    mirrors the decoder state),
  * ``LMGen`` built with the same args (sample_rate, frame_rate,
    audio_silence_frame_cnt, sampling temps/top-k),
  * warmup, then voice-prompt + system-text-prompt injection via
    ``lm_gen.step_system_prompts(mimi)``.

Weights load from a local snapshot dir when one is given. Otherwise they are
downloaded from the gated HF repo. torch/moshi are imported lazily in ``start``
so the rest of the framework runs without a GPU.
"""
from __future__ import annotations

import asyncio
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..agent import FullDuplexAgent, StepOutput
from ..audio import FRAME_SIZE, silence_frame


def _wrap_system(text: str) -> str:
    t = text.strip()
    if t.startswith("<system>") and t.endswith("<system>"):
        return t
    return f"<system> {t} <system>"


@dataclass
class PersonaPlexConfig:
    model_dir: str | None = None        # local snapshot dir (preferred)
    hf_repo: str = "nvidia/personaplex-7b-v1"
    voice_prompt: str | None = "NATF0.pt"  # fixed default voice, for reproducibility
    text_prompt: str = "You enjoy having a good, curious conversation."
    device: str = "cuda"
    temp_audio: float = 0.8
    temp_text: float = 0.7
    topk_audio: int = 250
    topk_text: int = 25
    cpu_offload: bool = False
    # Seed torch/cuda/numpy/random before each conversation is primed, as
    # moshi.offline's per-call seed_all does. Set to None for unseeded runs.
    seed: int | None = 42424242


class PersonaPlexAgent(FullDuplexAgent):
    def __init__(self, name: str = "PersonaPlex", *, config: PersonaPlexConfig | None = None,
                 speak_first: bool = False) -> None:
        super().__init__(name, speak_first=speak_first)
        self.cfg = config or PersonaPlexConfig()
        self._torch = None
        self._mimi = None
        self._other_mimi = None
        self._lm_gen = None
        self._tok = None

    # ---- loading -----------------------------------------------------------
    def _resolve(self, name: str) -> str:
        """Local snapshot path if present, else download the single file."""
        if self.cfg.model_dir:
            p = os.path.join(self.cfg.model_dir, name)
            if os.path.exists(p):
                return p
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.cfg.hf_repo, name)

    def _resolve_voice(self) -> str:
        cfg = self.cfg
        vp = cfg.voice_prompt
        if vp and os.path.isabs(vp) and os.path.exists(vp):
            return vp
        # find a voices directory (in model_dir, or extracted from voices.tgz there)
        vdir = None
        if cfg.model_dir:
            cand = os.path.join(cfg.model_dir, "voices")
            tgz = os.path.join(cfg.model_dir, "voices.tgz")
            if os.path.isdir(cand):
                vdir = cand
            elif os.path.exists(tgz):
                with tarfile.open(tgz, "r:gz") as tar:
                    tar.extractall(path=cfg.model_dir)
                vdir = cand
        if vdir is None:
            # fall back to HF voices.tgz
            from huggingface_hub import hf_hub_download
            tgz = Path(hf_hub_download(cfg.hf_repo, "voices.tgz"))
            vdir = str(tgz.parent / "voices")
            if not os.path.isdir(vdir):
                with tarfile.open(tgz, "r:gz") as tar:
                    tar.extractall(path=tgz.parent)
        if vp:
            cand = os.path.join(vdir, vp)
            if os.path.exists(cand):
                return cand
        # default: first .pt in the voices dir
        pts = sorted(f for f in os.listdir(vdir) if f.endswith(".pt"))
        if not pts:
            raise FileNotFoundError(f"no voice .pt files found in {vdir}")
        return os.path.join(vdir, pts[0])

    def _load(self) -> None:
        import torch
        import sentencepiece
        from moshi.models import loaders, LMGen

        self._torch = torch
        dev = self.cfg.device

        mimi_w = self._resolve(loaders.MIMI_NAME)
        moshi_w = self._resolve(loaders.MOSHI_NAME)
        tok_p = self._resolve(loaders.TEXT_TOKENIZER_NAME)

        self._mimi = loaders.get_mimi(mimi_w, dev)
        self._other_mimi = loaders.get_mimi(mimi_w, dev)
        self._tok = sentencepiece.SentencePieceProcessor(tok_p)

        lm = loaders.get_moshi_lm(moshi_w, device=dev, cpu_offload=self.cfg.cpu_offload)
        lm.eval()

        mimi = self._mimi
        self._lm_gen = LMGen(
            lm,
            audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
            sample_rate=mimi.sample_rate,
            device=dev,
            frame_rate=mimi.frame_rate,
            save_voice_prompt_embeddings=False,
            use_sampling=True,
            temp=self.cfg.temp_audio,
            temp_text=self.cfg.temp_text,
            top_k=self.cfg.topk_audio,
            top_k_text=self.cfg.topk_text,
        )
        self._mimi.streaming_forever(1)
        self._other_mimi.streaming_forever(1)
        self._lm_gen.streaming_forever(1)

        # Warmup to prime CUDA graphs and streaming state, as offline.warmup does.
        with torch.no_grad():
            for _ in range(4):
                chunk = torch.zeros(1, 1, FRAME_SIZE, dtype=torch.float32, device=dev)
                codes = self._mimi.encode(chunk)
                _ = self._other_mimi.encode(chunk)
                for c in range(codes.shape[-1]):
                    tk = self._lm_gen.step(codes[:, :, c : c + 1])
                    if tk is None:
                        continue
                    _ = self._mimi.decode(tk[:, 1:9])
                    _ = self._other_mimi.decode(tk[:, 1:9])
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # The voice and system-text prompt are set here once. Priming can be
        # re-run per conversation.
        voice = self._resolve_voice()
        if voice.endswith(".pt"):
            self._lm_gen.load_voice_prompt_embeddings(voice)
        else:
            self._lm_gen.load_voice_prompt(voice)
        tp = self.cfg.text_prompt or ""
        self._lm_gen.text_prompt_tokens = (
            self._tok.encode(_wrap_system(tp)) if tp else None
        )
        self._prime()

    def _prime(self) -> None:
        """Reset streaming state and re-inject the voice + system-text prompt, so
        each conversation starts fresh. Without this, a long-lived server keeps
        stale streaming state and the model does not open the conversation.

        When ``cfg.seed`` is set, the RNGs are re-seeded here for every
        conversation, as moshi.offline's per-call seed_all does."""
        if self.cfg.seed is not None:
            t = self._torch
            t.manual_seed(self.cfg.seed)
            if t.cuda.is_available():
                t.cuda.manual_seed_all(self.cfg.seed)
            import random as _r, numpy as _np
            _r.seed(self.cfg.seed); _np.random.seed(self.cfg.seed)
        self._mimi.reset_streaming()
        self._other_mimi.reset_streaming()
        self._lm_gen.reset_streaming()
        self._lm_gen.step_system_prompts(self._mimi)
        self._mimi.reset_streaming()

    async def start(self) -> None:
        await asyncio.to_thread(self._load)

    async def reset(self) -> None:
        if self._lm_gen is not None:
            await asyncio.to_thread(self._prime)

    async def apply_config(self, *, system_prompt: str | None = None,
                           voice: str | None = None, seed: int | None = None) -> None:
        """Swap the system-text prompt, voice and/or seed on the loaded model and
        re-prime it without reloading weights. A long-lived server can then take
        a new persona/voice per connection (CONFIG opcode), as Raon's gateway
        takes session params on connect.

        Pass a different ``seed`` for each repetition. Otherwise the default
        ``cfg.seed`` is re-applied on every ``_prime()``, and repeated runs of
        the same persona are bit-identical."""
        if self._lm_gen is not None:
            await asyncio.to_thread(self._apply_config_sync, system_prompt, voice, seed)

    def _apply_config_sync(self, system_prompt: str | None, voice: str | None,
                           seed: int | None = None) -> None:
        if seed is not None:
            self.cfg.seed = seed
        if voice:
            self.cfg.voice_prompt = voice
            v = self._resolve_voice()
            if v.endswith(".pt"):
                self._lm_gen.load_voice_prompt_embeddings(v)
            else:
                self._lm_gen.load_voice_prompt(v)
        if system_prompt is not None:
            self.cfg.text_prompt = system_prompt
            self._lm_gen.text_prompt_tokens = (
                self._tok.encode(_wrap_system(system_prompt)) if system_prompt else None
            )
        self._prime()

    # ---- per-tick ----------------------------------------------------------
    async def step(self, heard: np.ndarray) -> StepOutput:
        return await asyncio.to_thread(self._step_sync, heard)

    def _step_sync(self, heard: np.ndarray) -> StepOutput:
        torch = self._torch
        frame = torch.from_numpy(np.ascontiguousarray(heard, dtype=np.float32))
        frame = frame.reshape(1, 1, FRAME_SIZE).to(self.cfg.device)
        with torch.no_grad():
            codes = self._mimi.encode(frame)                 # [1, 8, 1]
            tokens = self._lm_gen.step(codes)                # [1, 9, 1] or None
            if tokens is None:
                return StepOutput(audio=silence_frame())
            pcm = self._mimi.decode(tokens[:, 1:9])          # [1, 1, 1920]
            _ = self._other_mimi.decode(tokens[:, 1:9])      # keep mirror primed
            out = pcm.detach().cpu().numpy()[0, 0]
        text = self._decode_text(int(tokens[0, 0, 0].item()))
        return StepOutput(audio=out, text=text)

    def _decode_text(self, token: int) -> str:
        # As in offline.py, skip EPAD (0) and PAD (3). Other ids are real pieces.
        if token in (0, 3) or self._tok is None:
            return ""
        try:
            return self._tok.id_to_piece(token).replace("▁", " ")
        except Exception:
            return ""

    async def aclose(self) -> None:
        self._mimi = self._other_mimi = self._lm_gen = self._tok = None
