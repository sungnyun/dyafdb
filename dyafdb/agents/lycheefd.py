"""Lychee-FD full-duplex agent (in-process), adapted to the 80 ms bridge.

Lychee-FD's offline entry point,
``SingleTurnGenerationFramework.full_chunk_stream_offline_generation``, cannot
sit behind ``step(heard) -> frame``. It takes the whole wav up front, returns
token events without synthesising any audio, and keeps no session state across
calls.

The runtime also ships a realtime path, and this adapter drives it.

* ``HFRealtimeV9GenerationFramework.create_incremental_stream_session`` keeps
  the KV caches and the listen/speak/backchannel (L/S/B) state machine alive
  across calls. ``advance_stream(chunk, audio_is_incremental=True)`` consumes
  only the new audio. The model runs at 25 tokens/s and decides once per
  ``control_token_chunk_size`` (10) tokens, that is every 0.4 s. Each decision
  is one of keep listening, start speaking, keep speaking or start listening.
  The decision is the model's own. The bridge adds no VAD and no endpointing.
  A speaking window still takes in the partner's audio, so the model can stop
  in the middle of an utterance.
* ``StreamingDecoder`` turns the raw token events into text deltas and
  ``audio_chunk`` events. The latter carry codec speech tokens, already offset
  into the vocoder's id space.
* Step-Audio2 ``Token2wav`` streams those tokens into 24 kHz PCM. That is the
  bridge's rate, so the output needs no resampling. The vocoder buffers
  ``hop + lookahead`` tokens per synthesis call. Audio therefore trails the
  model's decisions by about (hop + lookahead) / 25 s, which is about 1.1 s
  with the defaults. Timing metrics include this lag. The adapter cannot
  remove it.

The glue follows ``agents/minicpmo.py``. The model runs in a worker thread.
``step()`` only moves audio between queues. A limit on the input backlog holds
the free-running bridge to the speed at which the model consumes audio.

Opener: the model can open by itself when the role prompt invites it, but a
dialogue cannot rely on that. For the ``speak_first`` seat the adapter raises
the session's ``start_speak_token_factor`` until the first listen-to-speak
transition, then restores it. This upstream parameter scales the
start-speaking control logit. Its realtime default is 1.2.

Serving is described in ``docs/models.md``. A self-play pair shares one copy of
the weights::

    python -m dyafdb.server --agent lychee-fd --port P
    python -m dyafdb.server --agent lychee-fd --port P --pair-port Q

Model dir: ``LYCHEEFD_MODEL_DIR`` (default
``models/Lychee-FD/lychee_full_duplex`` under the repository root).
"""
from __future__ import annotations

import os
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..agent import FullDuplexAgent, StepOutput
from ..audio import FRAME_SIZE, silence_frame

MODEL_SR = 16000            # model ingest rate

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEF_ROOT = str(_REPO_ROOT / "models" / "Lychee-FD")
_DEF_REPO = str(_REPO_ROOT / "third_party" / "Lychee-FD")

#: The session reads the role prompt by tokenizing the runtime module's global
#: ``SYSTEM_MESSAGE_PREFIX`` when it is constructed. When two seats share one
#: process (self-play on one GPU), setting the global and constructing the
#: session must happen as one step. Otherwise seat A can pick up seat B's
#: role prompt.
_PRIME_LOCK = threading.Lock()


@dataclass
class LycheeFDConfig:
    #: None reads LYCHEEFD_MODEL_DIR, then models/Lychee-FD/lychee_full_duplex.
    model_dir: str | None = None
    #: None reads LYCHEEFD_TOKEN2WAV_DIR, then models/Lychee-FD/token2wav.
    token2wav_dir: str | None = None
    #: Lychee-FD source checkout. None reads LYCHEEFD_REPO, then
    #: third_party/Lychee-FD.
    repo_dir: str | None = None
    device: str = "cuda"
    system_prompt: str = "You enjoy having a good, curious conversation."
    seed: int | None = 42424242
    #: Token2wav voice-clone reference (wav, 16 kHz or higher). None reads
    #: LYCHEEFD_PROMPT_WAV, then a default voice from the Lychee-FD checkout.
    #: The ``voice`` argument of ``apply_config`` replaces it.
    prompt_wav: str | None = None
    #: start-speaking logit scale, upstream realtime default
    start_speak_token_factor: float = 1.2
    #: start-speaking logit scale while the speak_first seat has not yet spoken
    opener_start_speak_factor: float = 4.0
    #: the opener boost lasts at most this many 0.4 s decision windows
    opener_max_windows: int = 12
    #: forwarded to the framework (upstream backchannel switch)
    allowing_backchannel: bool = False
    #: Vocoder hop, in speech tokens per synthesis call (upstream default 25,
    #: which is 1 s). The lookahead (3 tokens) comes from the flow config. A
    #: smaller hop lowers the audio lag. LYCHEEFD_T2W_HOP overrides it.
    t2w_hop: int = 25


class LycheeFDAgent(FullDuplexAgent):
    """Bridges Lychee-FD's incremental realtime session to 80 ms lockstep."""

    #: Backpressure threshold, in 80 ms frames (15 frames is three 0.4 s
    #: decision windows). The reason is the same as in minicpmo.py. ``step()``
    #: returns at once, with silence when nothing is ready, so a free-running
    #: bridge would push a 60 s conversation through in seconds of wall time.
    #: Waiting when the worker falls a few windows behind holds the bridge to
    #: the speed at which the model consumes audio.
    MAX_BACKLOG_FRAMES = 15

    def __init__(self, name: str = "Lychee-FD", *, config: LycheeFDConfig | None = None,
                 speak_first: bool = False,
                 share_runtime_with: "LycheeFDAgent | None" = None) -> None:
        super().__init__(name, speak_first=speak_first)
        self.cfg = config or LycheeFDConfig()
        #: Self-play on one GPU. The LLM (about 24 GB) does not fit twice. All
        #: per-conversation state lives in the session object (KV caches,
        #: generated ids, audio caches) and in each seat's Token2wav stream
        #: cache. A second seat can therefore share the loaded framework and
        #: create only its own session and vocoder (about 1.2 GB).
        self._share = share_runtime_with
        self._fw = None
        self._session = None
        self._decoder = None
        self._t2w = None
        self._in_q: queue.Queue[np.ndarray] = queue.Queue()
        self._text_q: queue.Queue[str] = queue.Queue()
        self._out_buf: queue.Queue[np.ndarray] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        #: A reset builds a fresh session and can race the worker's
        #: advance_stream, as prepare() can in minicpmo.py. One lock guards
        #: both. Without it the reset lands mid-chunk and the KV caches fall
        #: out of sync.
        self._session_lock = threading.RLock()
        self._acc16 = np.zeros(0, dtype=np.float32)
        self._residual = np.zeros(0, dtype=np.float32)
        self._window = 6400          # 16 kHz samples per window, reset at load
        #: The vocoder runs on its own thread. Flow and HiFT synthesis for one
        #: hop can take longer than the 0.4 s window budget. On its own thread
        #: it overlaps the next decision window instead of delaying it.
        self._tts_q: queue.Queue[tuple] = queue.Queue()
        self._tts_worker: threading.Thread | None = None
        self._opening_left = 0

    # ---- lifecycle --------------------------------------------------------
    def _load(self) -> None:
        import torch
        self._torch = torch
        repo = self.cfg.repo_dir or os.environ.get("LYCHEEFD_REPO", _DEF_REPO)
        for p in (repo, os.path.join(repo, "third_party", "Step-Audio2")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from lychee_fd.runtime import vllm_generation as VG
        from lychee_fd.runtime import hf_v9_generation as HG
        from lychee_fd.runtime.hf_v9_realtime import HFRealtimeV9GenerationFramework
        from token2wav import Token2wav
        self._VG, self._HG = VG, HG

        if self.cfg.seed is not None:
            torch.manual_seed(self.cfg.seed)
        if self._share is not None:
            if self._share._fw is None:
                raise RuntimeError("share_runtime_with agent must be started first")
            self._fw = self._share._fw
            self._window = self._share._window
        mdir = self.cfg.model_dir or os.environ.get(
            "LYCHEEFD_MODEL_DIR", os.path.join(_DEF_ROOT, "lychee_full_duplex"))
        if self._fw is None:
            self._fw = HFRealtimeV9GenerationFramework(
                model_type="V9",
                model_path=mdir,
                device=self.cfg.device,
                attn_implementation=os.environ.get("LYCHEEFD_ATTN", "eager"),
                torch_dtype=torch.bfloat16,
                # The framework default (align_audio_input=False) does not
                # match this checkpoint. Without alignment the model does not
                # receive the input audio.
                align_audio_input=True,
                allowing_backchannel=self.cfg.allowing_backchannel,
            )
            self._window = int(round(self._fw.window_second * MODEL_SR))

        # Two seats that share this framework must not run forward passes at
        # the same time. Concurrent advances corrupt both sessions within
        # seconds: KV length mismatches appear, and every later window fails.
        # Strictly serialized advances of the same two sessions run cleanly.
        # The lock lives on the framework, and a seat holds it for one 0.4 s
        # window advance.
        if not hasattr(self._fw, "_shared_model_lock"):
            self._fw._shared_model_lock = threading.Lock()

        t2w_dir = self.cfg.token2wav_dir or os.environ.get(
            "LYCHEEFD_TOKEN2WAV_DIR", os.path.join(_DEF_ROOT, "token2wav"))
        self._t2w = Token2wav(t2w_dir)
        self._t2w_hop = max(1, int(os.environ.get("LYCHEEFD_T2W_HOP",
                                                  str(self.cfg.t2w_hop))))
        self._t2w_la = max(0, int(getattr(self._t2w, "stream_lookahead_len", 3)))
        self._prompt_wav = self.cfg.prompt_wav or os.environ.get(
            "LYCHEEFD_PROMPT_WAV",
            os.path.join(repo, "frontend", "public", "clone_24k_mono",
                         "default_female.wav"))
        # Prompt conditioning is cached per wav. Warm it here, so the first
        # utterance does not wait seconds for it.
        self._t2w.set_stream_cache(self._prompt_wav)
        self._start_session()

    def _start_session(self) -> None:
        """(Re)build the incremental session with this conversation's role prompt.

        The session tokenizes the module-level ``SYSTEM_MESSAGE_PREFIX`` at
        construction, so the role prompt goes there. A fresh session is the
        reset. KV caches, state machine and audio caches all start clean.
        ``close()`` releases the old session.
        """
        self._opening_left = self.cfg.opener_max_windows if self.speak_first else 0
        self._rs_tail = None   # resampler context must not cross conversations
        with self._session_lock, _PRIME_LOCK:
            prefix = f"<|BOT|>system\n{self.cfg.system_prompt}<|EOT|>"
            # Both runtime modules define their own copy, so set both. The
            # session reads the one in vllm_generation.
            self._VG.SYSTEM_MESSAGE_PREFIX = prefix
            self._HG.SYSTEM_MESSAGE_PREFIX = prefix
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
            # merge-KV cache entries are keyed by the old session's tensors
            cache = getattr(self._fw.model, "_merge_cache_by_past_id", None)
            if isinstance(cache, dict):
                cache.clear()
            self._session = self._fw.create_incremental_stream_session(
                initial_listening_state="l",
                start_speak_token_factor=(
                    self.cfg.opener_start_speak_factor if self.speak_first
                    else self.cfg.start_speak_token_factor),
                audio_incremental_mode=True,
            )
            self._decoder = self._VG.StreamingDecoder(
                self._fw.tokenizer, self._fw,
                tts_chunk_size=self._fw.control_token_chunk_size)
            with self._tts_q.mutex:
                self._tts_q.queue.clear()
            self._tts_q.put(("drop",))
            self._acc16 = np.zeros(0, dtype=np.float32)

    async def start(self) -> None:
        import asyncio
        await asyncio.to_thread(self._load)
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()
        self._tts_worker = threading.Thread(target=self._run_tts, daemon=True)
        self._tts_worker.start()

    async def reset(self) -> None:
        import asyncio
        for q in (self._in_q, self._out_buf, self._text_q):
            with q.mutex:
                q.queue.clear()
        self._residual = np.zeros(0, dtype=np.float32)
        await asyncio.to_thread(self._start_session)
        for q in (self._out_buf, self._text_q):
            with q.mutex:
                q.queue.clear()

    async def apply_config(self, *, system_prompt: str | None = None,
                           voice: str | None = None, seed: int | None = None) -> None:
        import asyncio
        if seed is not None:
            self.cfg.seed = seed
            self._torch.manual_seed(seed)
        if system_prompt is not None:
            self.cfg.system_prompt = system_prompt
        if voice:
            self._prompt_wav = voice
            await asyncio.to_thread(self._t2w.set_stream_cache, voice)
        await asyncio.to_thread(self._start_session)

    # ---- worker thread: one advance per 0.4 s window ----------------------
    def _run_worker(self) -> None:
        while not self._stop.is_set():
            try:
                frame24 = self._in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._advance(frame24)
            except Exception as e:      # log and continue, so the clock keeps running
                print(f"[lycheefd:{self.name}] worker error: "
                      f"{type(e).__name__}: {e}", flush=True)

    def _advance(self, frame24: np.ndarray) -> None:
        self._acc16 = np.concatenate([self._acc16, self._to_model_rate(frame24)])
        if len(self._acc16) < self._window:
            return
        chunk16, self._acc16 = (self._acc16[:self._window],
                                self._acc16[self._window:])
        with self._session_lock, self._fw._shared_model_lock:
            self._advance_locked(chunk16)

    def _advance_locked(self, chunk16: np.ndarray) -> None:
        opening = self._opening_left > 0
        for raw in self._session.advance_stream(
                chunk16, emit_generation_complete=False,
                audio_is_incremental=True):
            for ev in self._decoder.feed(raw):
                self._handle_event(ev)
        if opening:
            self._opening_left -= 1
            if self._session.get_listening_state() != "l" or self._opening_left == 0:
                # it spoke, or the boost ran out, so restore the normal factor
                self._opening_left = 0
                self._session.start_speak_token_factor = \
                    self.cfg.start_speak_token_factor

    def _handle_event(self, ev: dict) -> None:
        et = ev.get("type")
        if et == "text_delta":
            if ev.get("delta"):
                # Text goes through the vocoder queue, not straight to
                # _text_q. The text stream must record only what was voiced,
                # as in the other adapters. An interrupt drops the
                # unsynthesized audio tail, and the text of that tail must be
                # dropped with it. Otherwise the text stream holds words the
                # model never said. That inflates audio/text divergence, and
                # the judge reads words that were never spoken.
                self._tts_q.put(("text", ev["delta"]))
        elif et == "event_start":
            self._tts_q.put(("start",))
        elif et == "audio_chunk":
            # keep only ids inside the codec vocabulary (6561 speech tokens)
            toks = [int(t) for t in ev.get("stoken_ids", []) if int(t) < 6561]
            if toks:
                self._tts_q.put(("tokens", toks))
        elif et == "event_end":
            # An interrupt means the model yielded mid-utterance. Drop the
            # unsynthesized tail.
            self._tts_q.put(("drop",) if ev.get("interrupt") else ("flush",))

    # ---- vocoder thread: ordered commands from the model worker ------------
    def _run_tts(self) -> None:
        buf: list[int] = []
        pend_text: list[str] = []   # text awaiting its audio to be synthesised
        active = False
        emit = self._t2w_hop + self._t2w_la

        def release_text() -> None:
            for piece in pend_text:
                self._text_q.put(piece)
            pend_text.clear()

        while not self._stop.is_set():
            try:
                cmd = self._tts_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if cmd[0] == "start":
                    # new utterance: reset the streaming vocoder caches
                    self._t2w.set_stream_cache(self._prompt_wav)
                    buf, active = [], True
                elif cmd[0] == "text":
                    pend_text.append(cmd[1])
                elif cmd[0] == "tokens":
                    if not active:        # fallback, the decoder normally sends a start first
                        self._t2w.set_stream_cache(self._prompt_wav)
                        active = True
                    buf.extend(cmd[1])
                    while len(buf) > emit:
                        pcm = self._t2w.stream(buf[:emit], self._prompt_wav,
                                               last_chunk=False)
                        buf = buf[self._t2w_hop:]
                        self._push_pcm(pcm)
                        # this PCM covers all text generated before it
                        release_text()
                elif cmd[0] == "flush":
                    if buf:
                        pcm = self._t2w.stream(buf, self._prompt_wav,
                                               last_chunk=True)
                        self._push_pcm(pcm)
                    release_text()        # the utterance finished, so all its text was voiced
                    buf, active = [], False
                elif cmd[0] == "drop":
                    # Interrupted. The unsynthesized audio tail is discarded,
                    # and its pending text, never voiced, goes with it.
                    pend_text.clear()
                    buf, active = [], False
            except Exception as e:
                print(f"[lycheefd] tts error: {type(e).__name__}: {e}",
                      flush=True)
                pend_text.clear()
                buf, active = [], False

    def _push_pcm(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        wav = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32767.0
        if wav.size:
            self._out_buf.put(wav)

    #: 24 kHz context carried between frames, so the polyphase filter sees
    #: real history instead of a zero edge at every 80 ms boundary (240
    #: samples, 10 ms).
    _RS_CTX = 240

    def _to_model_rate(self, frame24: np.ndarray) -> np.ndarray:
        # Anti-aliased 24 kHz to 16 kHz resampling (ratio 2/3), matching the
        # librosa.resample call on upstream's input path. Linear interpolation
        # with np.interp folds energy above 8 kHz into the speech band, and
        # Lychee-FD's mel-based audio input is sensitive to that aliasing.
        import scipy.signal as _ss
        ctx = self._RS_CTX
        tail = getattr(self, "_rs_tail", None)
        if tail is None:
            tail = np.zeros(2 * ctx, dtype=np.float32)
        buf = np.concatenate([tail, np.asarray(frame24, dtype=np.float32)])
        out = _ss.resample_poly(buf, 2, 3).astype(np.float32)
        self._rs_tail = buf[-2 * ctx:]
        # Emit only the region with full filter context on both sides. Input
        # [ctx, len-ctx) maps to output [ctx*2//3, (len-ctx)*2//3). This adds
        # a fixed 10 ms input delay and removes the transient at each frame
        # edge.
        return out[ctx * 2 // 3:(len(buf) - ctx) * 2 // 3]

    # ---- per-tick ---------------------------------------------------------
    async def step(self, heard: np.ndarray) -> StepOutput:
        import asyncio
        self._in_q.put_nowait(np.asarray(heard, dtype=np.float32))
        while self._in_q.qsize() > self.MAX_BACKLOG_FRAMES and not self._stop.is_set():
            await asyncio.sleep(0.02)
        while len(self._residual) < FRAME_SIZE:
            try:
                self._residual = np.concatenate(
                    [self._residual, self._out_buf.get_nowait()])
            except queue.Empty:
                break
        if len(self._residual) >= FRAME_SIZE:
            out, self._residual = (self._residual[:FRAME_SIZE],
                                   self._residual[FRAME_SIZE:])
        else:
            out = silence_frame()
        pieces = []
        while True:
            try:
                pieces.append(self._text_q.get_nowait())
            except queue.Empty:
                break
        return StepOutput(audio=out, text="".join(pieces))

    def describe(self) -> dict:
        return {
            "agent_class": type(self).__name__,
            "api_path": "HFRealtimeV9 incremental session + Step-Audio2 token2wav",
            "max_backlog_frames": self.MAX_BACKLOG_FRAMES,
            "start_speak_token_factor": self.cfg.start_speak_token_factor,
            "opener_start_speak_factor": self.cfg.opener_start_speak_factor,
            "opener_max_windows": self.cfg.opener_max_windows,
            "allowing_backchannel": self.cfg.allowing_backchannel,
            "t2w_hop": getattr(self, "_t2w_hop", self.cfg.t2w_hop),
            "prompt_wav": getattr(self, "_prompt_wav", self.cfg.prompt_wav),
            "shared_runtime": self._share is not None,
            "seed": self.cfg.seed,
        }

    async def aclose(self) -> None:
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=3.0)
        if self._tts_worker is not None:
            self._tts_worker.join(timeout=3.0)
