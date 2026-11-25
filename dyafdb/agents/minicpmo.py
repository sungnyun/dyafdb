"""MiniCPM-o 4.5 full-duplex agent (in-process), adapted to the 80 ms bridge.

MiniCPM-o ships two streaming APIs. Only one of them is full-duplex.

* ``MiniCPMO`` is the class ``AutoModel`` returns, and it is turn-based. The
  caller marks the end of the user's turn with ``is_last_chunk=True``, and that
  triggers generation. Generation then runs to completion and takes no further
  input. A dialogue between two models has no turn boundary to mark, so this
  class does not fit the bridge.
* ``MiniCPMODuplex`` is reached with ``model.as_duplex()`` and reuses the loaded
  weights. It implements the model's duplex mode (Omni-Flow). Each 1 s chunk
  gets one ``streaming_prefill`` and one ``streaming_generate``. Every chunk the
  model returns ``is_listen``, its own decision whether to speak now. This
  adapter drives that interface.

Mapping onto ``step(heard) -> frame``:

    in:  every resampled frame goes to ``streaming_prefill``. The model buffers
         internally and returns ``success: False`` ("audio not enough") until it
         has a full chunk. The adapter does no chunking of its own.
    out: whatever ``streaming_generate`` returns (24 kHz, the bridge's rate)
         goes into a buffer. Each ``step()`` releases exactly one frame.

Generation blocks, so the model runs in a worker thread. ``step()`` only moves
audio between queues, which keeps the bridge's lockstep clock.

Timing: the model decides once per 1 s chunk, so it reacts at 1 s granularity.
Frame-level models react at 80 ms. Timing measures for this model are
quantised at that scale and are not directly comparable in absolute terms.

Serving is described in ``docs/models.md``::

    python -m dyafdb.server --agent minicpm-o --port PORT

Model dir: ``MINICPMO_MODEL_DIR`` (default ``models/MiniCPM-o-4_5`` under the
repository root).
"""
from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..agent import FullDuplexAgent, StepOutput
from ..audio import FRAME_SIZE, SAMPLE_RATE, silence_frame

_DEF_MODEL_DIR = str(Path(__file__).resolve().parents[2] / "models" / "MiniCPM-o-4_5")
MODEL_SR = 16000            # duplex input rate (see _default_duplex_params)

#: The role prompt must sit inside a conversational framing. Passed alone as
#: the system prompt, the model reads it aloud. The framing follows the model's
#: own ``get_sys_prompt(mode="audio_assistant")`` text, which tells it to chat
#: in a human-like, oral style. With that text in front, the model treats the
#: role prompt as who it is, not as something to say. The system turn is laid
#: out as [SYSTEM_FRAMING] [reference voice audio] [AUDIO_ASSISTANT_SUFFIX +
#: role prompt].
SYSTEM_FRAMING = "Clone the voice in the provided audio prompt."

#: The suffix of ``get_sys_prompt(mode="audio_assistant", language="en")``,
#: verbatim. ``prepare()`` cannot place text after the reference audio, so
#: ``_start_session`` feeds the whole system turn itself, through the same
#: token-feed path that ``prepare()`` uses.
AUDIO_ASSISTANT_SUFFIX = (
    "Please assist users while maintaining this voice style. Please answer "
    "the user's questions seriously and in a high quality. Please chat with "
    "the user in a highly human-like and oral style. You are a helpful "
    "assistant developed by ModelBest: MiniCPM-Omni."
)


@dataclass
class MiniCPMOConfig:
    model_dir: str | None = None
    device: str = "cuda"
    system_prompt: str = "You enjoy having a good, curious conversation."
    seed: int | None = 42424242
    #: Voice-clone reference wav, also used as the token2wav prompt. None uses
    #: ``assets/system_ref_audio.wav`` inside the model dir.
    ref_audio: str | None = None
    #: Forwarded to ``as_duplex(**kwargs)``. The parameter set and its defaults
    #: are in ``MiniCPMODuplex._default_duplex_params``.
    duplex_params: dict = field(default_factory=dict)
    max_new_speak_tokens_per_chunk: int = 20
    decode_mode: str = "sampling"
    #: Opener. The ``speak_first`` seat scales the listen token's probability
    #: by this factor at decode, for at most ``opener_max_chunks`` chunks or
    #: until it first speaks. ``streaming_generate`` takes the scale per call,
    #: so only the opening chunks are biased. The model's
    #: ``force_listen_count`` cannot do this job, because it forces listening.
    opener_listen_prob_scale: float = 0.0
    opener_max_chunks: int = 3
    #: The seat that does not open is held in listening for this many chunks
    #: (about 4 s) through ``force_listen_count``, so its first words are a
    #: reply. Without it the model may start speaking about 1.6 s in, before it
    #: has heard anything. With no dialogue context it then tends to read out
    #: its role prompt.
    follower_listen_chunks: int = 4


class MiniCPMOAgent(FullDuplexAgent):
    """Bridges MiniCPM-o 4.5's Omni-Flow duplex API to 80 ms lockstep."""

    def __init__(self, name: str = "MiniCPM-o", *, config: MiniCPMOConfig | None = None,
                 speak_first: bool = False) -> None:
        super().__init__(name, speak_first=speak_first)
        self.cfg = config or MiniCPMOConfig()
        self._model = None
        self._duplex = None
        self._in_q: queue.Queue[np.ndarray] = queue.Queue()
        self._text_q: queue.Queue[str] = queue.Queue()
        self._out_buf: queue.Queue[np.ndarray] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        #: ``prepare()`` resets the model's streaming state while the worker
        #: may be inside prefill or generate. Without this lock the reset lands
        #: mid-unit, and the next chunk fails with "register_unit_end called
        #: without register_unit_start" or "Key and Value must have the same
        #: sequence length".
        self._session_lock = threading.RLock()
        self._residual = np.zeros(0, dtype=np.float32)
        self._opening_left = 0      # opener chunks still to force

    # ---- lifecycle --------------------------------------------------------
    def _load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        mdir = self.cfg.model_dir or os.environ.get("MINICPMO_MODEL_DIR", _DEF_MODEL_DIR)
        self._torch = torch
        if self.cfg.seed is not None:
            torch.manual_seed(self.cfg.seed)
        self._model = AutoModel.from_pretrained(
            mdir, trust_remote_code=True, attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            init_vision=False, init_audio=True, init_tts=True,
        ).eval().to(self.cfg.device)
        self._tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
        self._model.init_tts()
        import librosa
        self._ref_path = self.cfg.ref_audio or os.path.join(
            mdir, "assets", "system_ref_audio.wav")
        self._ref16, _ = librosa.load(self._ref_path, sr=MODEL_SR, mono=True)
        # as_duplex() reuses the loaded weights, so there is no second copy
        self._duplex = self._model.as_duplex(**self.cfg.duplex_params)
        self._start_session()

    def _start_session(self) -> None:
        """(Re)prime the duplex session with this conversation's persona.

        ``prepare`` is also the reset: it calls ``_reset_streaming_state()``,
        ``decoder.reset()`` and ``init_streaming_processor()`` internally, so
        nothing else is needed between conversations.
        """
        # Both seats start in silence. Without a forced opener neither side
        # may ever speak, and the whole recording stays silent.
        self._opening_left = self.cfg.opener_max_chunks if self.speak_first else 0
        with self._session_lock:
            d = self._duplex
            # prepare() is called only for its resets (streaming state,
            # decoder, token2wav cache). A single space replaces its default
            # system prompt ("Streaming Omni Conversation.") and leaves an
            # empty system turn, which is harmless. The real system message is
            # fed below as one turn with the reference audio inside it, in the
            # layout of get_sys_prompt(mode="audio_assistant") followed by the
            # role prompt. Keep it as one turn, or the model reads parts of the
            # role prompt aloud.
            d.prepare(prefix_system_prompt=" ", ref_audio=None,
                      prompt_wav_path=self._ref_path)
            def _feed_text(t):
                for tid in d.tokenizer.encode(t, add_special_tokens=False):
                    d.decoder.feed(d.decoder.embed_token(tid))
            _feed_text("<|im_start|>system\n" + SYSTEM_FRAMING + "\n<|audio_start|>")
            data = d.processor.process_audio([self._ref16])
            nested = d.model.get_audio_embedding(
                data, chunk_length=d.model.config.audio_chunk_length)
            embeds = self._torch.cat([t for g in nested for t in g], dim=0)
            d.decoder.feed(embeds)
            _feed_text("<|audio_end|>" + AUDIO_ASSISTANT_SUFFIX + "\n"
                       + self.cfg.system_prompt + "<|im_end|>")
            # Set per seat and per conversation. prepare() has just reset
            # _streaming_generate_count, so this counts from the conversation's
            # first chunk.
            d.force_listen_count = (0 if self.speak_first
                                    else self.cfg.follower_listen_chunks)

    async def start(self) -> None:
        import asyncio
        await asyncio.to_thread(self._load)
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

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
            self.cfg.ref_audio = voice
        await asyncio.to_thread(self._start_session)

    # ---- worker thread: prefill every frame, generate once per chunk -------
    def _run_worker(self) -> None:
        while not self._stop.is_set():
            try:
                frame24 = self._in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._advance(frame24)
            except Exception as e:      # log and continue, so the clock keeps running
                print(f"[minicpmo] worker error: {type(e).__name__}: {e}",
                      flush=True)

    def _advance(self, frame24: np.ndarray) -> None:
        chunk16 = self._to_model_rate(frame24)
        with self._session_lock:
            self._advance_locked(chunk16)

    def _advance_locked(self, chunk16: np.ndarray) -> None:
        pre = self._duplex.streaming_prefill(audio_waveform=chunk16)
        # until a full chunk has arrived, the model buffers it and reports failure
        if not pre.get("success"):
            return
        opening = self._opening_left > 0
        r = self._duplex.streaming_generate(
            prompt_wav_path=self._ref_path,
            max_new_speak_tokens_per_chunk=self.cfg.max_new_speak_tokens_per_chunk,
            decode_mode=self.cfg.decode_mode,
            listen_prob_scale=(self.cfg.opener_listen_prob_scale if opening else 1.0),
        )
        if opening:
            self._opening_left -= 1
            if not r.get("is_listen"):
                self._opening_left = 0      # it spoke, so stop forcing it
        if r.get("text"):
            self._text_q.put(r["text"])
        wav = r.get("audio_waveform")
        if wav is None:
            return
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        # Push the chunk whether or not the model spoke. One chunk of output
        # per chunk of input keeps the output buffer in step with the bridge
        # clock. A listening chunk is silence.
        self._out_buf.put(wav)

    @staticmethod
    def _to_model_rate(frame24: np.ndarray) -> np.ndarray:
        idx = np.linspace(0, len(frame24) - 1,
                          int(len(frame24) * MODEL_SR / SAMPLE_RATE))
        return np.interp(idx, np.arange(len(frame24)),
                         frame24).astype(np.float32)

    #: Backpressure threshold, in 80 ms frames (26 frames is about two model
    #: chunks). ``step()`` returns at once, with silence when the output buffer
    #: is empty. Adapters that compute inside ``step()`` pace the bridge by
    #: themselves. This one computes in the worker, so without a limit the
    #: bridge runs far faster than real time. A 60 s conversation then passes
    #: in a few seconds of wall time, the worker hears only a few seconds of
    #: it, and the recording is silence. Waiting here when the worker falls
    #: about two chunks behind holds the bridge to the speed at which the model
    #: consumes audio, whatever the partner.
    MAX_BACKLOG_FRAMES = 26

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
            "api_path": "MiniCPMODuplex (as_duplex)",
            "system_framing": "conversational",
            "follower_listen_chunks": self.cfg.follower_listen_chunks,
            "max_backlog_frames": self.MAX_BACKLOG_FRAMES,
            "opener_listen_prob_scale": self.cfg.opener_listen_prob_scale,
            "opener_max_chunks": self.cfg.opener_max_chunks,
            "max_new_speak_tokens_per_chunk": self.cfg.max_new_speak_tokens_per_chunk,
            "decode_mode": self.cfg.decode_mode,
            "duplex_params": self.cfg.duplex_params,
            "seed": self.cfg.seed,
        }

    async def aclose(self) -> None:
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=3.0)
