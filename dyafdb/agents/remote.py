"""Generic raw-frame WebSocket client agent.

This is the client half of the local serving setup. Each model runs as its own
process pinned to one GPU and exposes the raw-frame protocol (see
``dyafdb.server``). The bridge process connects to both as plain frame relays
and does not import torch.

Protocol (``[1 byte kind][payload]``), the same opcodes as Raon's fd-demo
gateway::

    0x00 READY  server                 0x05 ERROR  server  UTF-8
    0x01 AUDIO  both    float32 LE PCM  0x06 CLOSE  both
    0x02 TEXT   server  UTF-8           0x07 PING / 0x08 PONG

Each ``step(heard)`` sends one AUDIO frame and waits up to ``recv_timeout``
seconds for one frame back, which keeps the server on the bridge's lockstep
clock.
"""
from __future__ import annotations

import asyncio
import json
import ssl
import sys
import traceback

import numpy as np

from ..agent import FullDuplexAgent, StepOutput
from ..audio import silence_frame

# Opcodes shared by client and server. 0..8 match Raon's fd-demo gateway
# (proto/messages.py). CONFIG=9 is an extension that only dyafdb.server
# understands. Raon's gateway rejects unknown opcodes, so CONFIG is sent only
# when ``connect_config`` is set.
READY, AUDIO, TEXT, SEQ_TRACE, SEQ_DELTA, ERROR, CLOSE, PING, PONG = range(9)

CONFIG = 9


def _warn(msg: str) -> None:
    """Print a connection problem to stderr. A dropped connection otherwise
    looks like a normal end of conversation (the agent just stops producing
    frames), and the transcript would be truncated without notice."""
    print(f"[remote] {msg}", file=sys.stderr, flush=True)


class RawFrameClientAgent(FullDuplexAgent):
    """Connects to a local raw-frame model server and relays frames."""

    def __init__(self, name: str, uri: str, *, speak_first: bool = False,
                 recv_timeout: float = 0.5,
                 connect_config: dict | None = None) -> None:
        super().__init__(name, speak_first=speak_first)
        self.uri = uri
        self.recv_timeout = recv_timeout
        # If set, a CONFIG opcode carrying this dict (e.g. {"system_prompt": ...,
        # "voice": ...}) is sent once on connect, so a dyafdb.server process can
        # re-prime its persona/voice without a restart. Leave it None for
        # servers that do not speak CONFIG (e.g. Raon's gateway).
        self.connect_config = connect_config
        self._ws = None
        self._reader_task: asyncio.Task | None = None
        self._out: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._text: list[str] = []
        self._ready = asyncio.Event()
        self._closed = False
        # Health counters: frames where the server missed its deadline and
        # silence was substituted (see step()). Read after a run to tell a model
        # that chose not to speak from a server that stalled.
        self.substituted_frames = 0
        self.total_frames = 0
        #: Adapter self-description sent by the server on READY (see
        #: FullDuplexAgent.describe). The recorder stores it in run.json.
        self.server_info: dict = {}

    def _build_uri(self) -> str:
        """Subclasses may override to append query params (persona/voice/etc.)."""
        return self.uri

    def _ssl_context(self):
        if not self._build_uri().startswith("wss"):
            return None
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    async def start(self) -> None:
        try:
            from websockets.asyncio.client import connect
        except Exception:
            from websockets import connect  # type: ignore
        self._ws = await connect(self._build_uri(), ssl=self._ssl_context(), max_size=None)
        self._reader_task = asyncio.create_task(self._reader())
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            pass
        # Send the per-connection config (if any) before the first AUDIO frame,
        # so the server applies the new persona/voice ahead of any step(). The
        # server re-sends READY once apply_config completes. Waiting for it means
        # start() returns, and the bridge starts its lead-in clock, only after
        # the model is re-primed. Otherwise the opener would appear to start late.
        if self.connect_config and self._ws is not None and not self._closed:
            try:
                self._ready.clear()
                await self._ws.send(bytes([CONFIG]) + json.dumps(self.connect_config).encode("utf-8"))
                await asyncio.wait_for(self._ready.wait(), timeout=30.0)
            except Exception:
                pass

    async def _reader(self) -> None:
        try:
            async for msg in self._ws:
                if isinstance(msg, str) or not msg:
                    continue
                kind, payload = msg[0], msg[1:]
                if kind == AUDIO:
                    self._out.put_nowait(np.frombuffer(payload, dtype="<f4").astype(np.float32))
                elif kind == TEXT:
                    self._text.append(payload.decode("utf-8", "ignore"))
                elif kind == READY:
                    if payload:
                        try:
                            self.server_info = json.loads(payload.decode("utf-8"))
                        except Exception:
                            pass
                    self._ready.set()
                elif kind == PING:
                    await self._ws.send(bytes([PONG]))
                elif kind in (CLOSE, ERROR):
                    if kind == ERROR:
                        _warn(f"[{self.name}] server sent ERROR: {payload.decode('utf-8', 'ignore')!r}")
                    self._closed = True
                    break
        except Exception:
            _warn(f"[{self.name}] reader connection dropped: {traceback.format_exc(limit=3)}")
            self._closed = True
        finally:
            self._ready.set()

    async def step(self, heard: np.ndarray) -> StepOutput:
        if self._closed or self._ws is None:
            return StepOutput(audio=silence_frame(), finished=self._closed)
        try:
            await self._ws.send(bytes([AUDIO]) + np.ascontiguousarray(heard, dtype="<f4").tobytes())
        except Exception:
            _warn(f"[{self.name}] send failed, ending: {traceback.format_exc(limit=3)}")
            self._closed = True
            return StepOutput(audio=silence_frame(), finished=True)
        try:
            pcm = await asyncio.wait_for(self._out.get(), timeout=self.recv_timeout)
        except asyncio.TimeoutError:
            # The server did not produce a frame in time, so silence is
            # substituted to keep the lockstep clock. A stalled server would then
            # look like a model choosing to stay quiet. The count lets analysis
            # invalidate runs whose silence is really a stall.
            self.substituted_frames += 1
            pcm = silence_frame()
        self.total_frames += 1
        text, self._text = "".join(self._text), []
        return StepOutput(audio=pcm, text=self._clean_text(text), finished=self._closed)

    def _clean_text(self, text: str) -> str:
        """Hook for subclasses to post-process detokenized text before it is
        recorded, e.g. to strip special tokens that a server forwards verbatim
        on the TEXT opcode. The default returns the text unchanged, which suits
        servers that already emit clean text, such as dyafdb.server."""
        return text

    async def aclose(self) -> None:
        try:
            if self._ws is not None and not self._closed:
                await self._ws.send(bytes([CLOSE]))
        except Exception:
            pass
        if self._reader_task is not None:
            self._reader_task.cancel()
        try:
            if self._ws is not None:
                await self._ws.close()
        except Exception:
            pass
