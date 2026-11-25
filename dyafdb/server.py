"""Local raw-frame model server: host one full-duplex agent behind a socket.

Each model runs in its own process on its own GPU, while the recorder stays a
thin, torch-free relay. Launch one server per model, pin it with
``CUDA_VISIBLE_DEVICES``, then point the recorder at both (see docs/models.md)::

    CUDA_VISIBLE_DEVICES=0 python -m dyafdb.server --agent personaplex --port 8011
    CUDA_VISIBLE_DEVICES=1 python -m dyafdb.server --agent minicpm-o --port 8020
    python -m dyafdb record --a pp --b mcpm --tasks T1-1 --out runs/my_batch \
        --a-url ws://localhost:8011 --b-url ws://localhost:8020

The server is **reactive**. For every AUDIO frame a client sends, it runs the
agent for exactly one 80 ms step and returns one AUDIO frame (plus any TEXT).
The whole conversation therefore stays on one lockstep clock driven by the
bridge, and the two models cannot drift apart.

It speaks the same opcodes as :mod:`dyafdb.agents.remote`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os

import numpy as np

from .agent import FullDuplexAgent
from .agents.remote import AUDIO, CLOSE, CONFIG, PING, PONG, READY, TEXT

ENCODING = "<f4"


async def _serve_connection(agent: FullDuplexAgent, ws) -> None:
    """Relay one websocket connection to ``agent``.

    The agent is assumed already started and is left alive after the connection
    ends. The server owns a single shared, pre-loaded agent, so the model loads
    once at startup rather than on the first frame of every connection.
    """
    # Shared, pre-loaded agent: re-prime for a fresh conversation.
    await agent.reset()
    try:
        await ws.send(bytes([READY]) + json.dumps(agent.describe()).encode("utf-8"))
    except Exception:
        return
    async for msg in ws:
        if isinstance(msg, str) or not msg:
            continue
        kind, payload = msg[0], msg[1:]
        if kind == CONFIG:
            # Client-supplied per-connection persona/voice. The client sends
            # it on connect, so it is applied before the first AUDIO frame.
            # It re-primes the agent in place without reloading weights.
            # Agents that do not support it (mock) ignore it.
            try:
                cfg = json.loads(payload.decode("utf-8")) if payload else {}
            except Exception:
                cfg = {}
            if "speak_first" in cfg:
                agent.speak_first = bool(cfg["speak_first"])
            _seed = cfg.get("seed")
            await agent.apply_config(
                system_prompt=cfg.get("system_prompt"), voice=cfg.get("voice"),
                seed=int(_seed) if _seed is not None else None)
            # Re-priming is slow because it runs the model through the whole
            # prompt sequence. READY is sent only after it completes, so the
            # client's start() blocks until the agent is primed. Otherwise
            # the bridge's lead-in clock would start while the model is still
            # re-priming, and the opener would appear to start late.
            await ws.send(bytes([READY]) + json.dumps(agent.describe()).encode("utf-8"))
        elif kind == AUDIO:
            heard = np.frombuffer(payload, dtype=ENCODING).astype(np.float32)
            out = await agent.step(heard)
            await ws.send(bytes([AUDIO]) + np.ascontiguousarray(out.audio, dtype=ENCODING).tobytes())
            if out.text:
                await ws.send(bytes([TEXT]) + out.text.encode("utf-8"))
            if out.finished:
                await ws.send(bytes([CLOSE]))
                break
        elif kind == PING:
            await ws.send(bytes([PONG]))
        elif kind == CLOSE:
            break


def build_agent(kind: str, *, device: str, speak_first: bool, system_prompt: str | None,
                voice: str | None):
    """Instantiate an agent by name. Heavy imports happen lazily inside."""
    kind = kind.lower()
    if kind in ("mock", "mock-a", "mock-b"):
        from .agents.mock import ConversationalMockAgent
        freq = 180.0 if kind != "mock-b" else 240.0
        return ConversationalMockAgent(kind, speak_first=speak_first, voice_freq=freq,
                                       turns=40)
    if kind == "personaplex":
        from .agents.personaplex import PersonaPlexAgent, PersonaPlexConfig
        _seed = os.environ.get("PERSONAPLEX_SEED")
        # Voice and seed fall back to the PersonaPlexConfig defaults unless set
        # here. Set PERSONAPLEX_SEED to an integer to change the seed, and pass
        # --voice to change the voice.
        kw = dict(
            model_dir=os.environ.get("PERSONAPLEX_MODEL_DIR"),
            device=device,
            text_prompt=system_prompt or "You enjoy having a good, curious conversation.",
        )
        if voice:
            kw["voice_prompt"] = voice
        if _seed:
            kw["seed"] = int(_seed)
        cfg = PersonaPlexConfig(**kw)
        return PersonaPlexAgent("PersonaPlex", config=cfg, speak_first=speak_first)
    if kind in ("minicpm-o", "minicpmo"):
        from .agents.minicpmo import MiniCPMOAgent, MiniCPMOConfig
        kw = dict(device=device)
        if system_prompt:
            kw["system_prompt"] = system_prompt
        _seed = os.environ.get("MINICPMO_SEED")
        if _seed:
            kw["seed"] = int(_seed)
        return MiniCPMOAgent("MiniCPM-o", config=MiniCPMOConfig(**kw),
                             speak_first=speak_first)
    if kind in ("lychee-fd", "lychee", "lycheefd"):
        from .agents.lycheefd import LycheeFDAgent, LycheeFDConfig
        kw = dict(device=device)
        if system_prompt:
            kw["system_prompt"] = system_prompt
        if voice:
            kw["prompt_wav"] = voice
        _seed = os.environ.get("LYCHEEFD_SEED")
        if _seed:
            kw["seed"] = int(_seed)
        return LycheeFDAgent("Lychee-FD", config=LycheeFDConfig(**kw),
                             speak_first=speak_first)
    raise SystemExit(f"unknown agent kind: {kind}")


async def _amain(args: argparse.Namespace) -> None:
    import websockets

    agent = build_agent(
        args.agent, device=args.device, speak_first=args.speak_first,
        system_prompt=args.system_prompt, voice=args.voice,
    )
    print(f"[server] loading {args.agent} (device={args.device}) ...", flush=True)
    await agent.start()
    print(f"[server] {args.agent} READY", flush=True)

    def handler_for(seat):
        # one pre-loaded, stateful agent per port: connections are serialized
        lock = asyncio.Lock()

        async def handler(ws):
            async with lock:
                await _serve_connection(seat, ws)
        return handler

    if args.pair_port is None:
        print(f"[server] {args.agent} listening on ws://{args.host}:{args.port}", flush=True)
        async with websockets.serve(handler_for(agent), args.host, args.port, max_size=None):
            await asyncio.Future()  # run forever
        return

    # Self-play on one GPU: a second seat that shares the loaded weights.
    from .agents.lycheefd import LycheeFDAgent, LycheeFDConfig
    if not isinstance(agent, LycheeFDAgent):
        raise SystemExit("--pair-port is only supported for --agent lychee-fd")
    seat_b = LycheeFDAgent("Lychee-FD", config=LycheeFDConfig(device=args.device),
                           share_runtime_with=agent)
    await seat_b.start()
    print(f"[server] {args.agent} listening on ws://{args.host}:{args.port} (seat A) and "
          f"ws://{args.host}:{args.pair_port} (seat B)", flush=True)
    async with websockets.serve(handler_for(agent), args.host, args.port, max_size=None), \
            websockets.serve(handler_for(seat_b), args.host, args.pair_port, max_size=None):
        await asyncio.Future()


def main() -> None:
    p = argparse.ArgumentParser(description="Local raw-frame full-duplex model server.")
    p.add_argument("--agent", required=True,
                   help="personaplex | minicpm-o | lychee-fd | mock | mock-b")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--pair-port", type=int, default=None,
                   help="lychee-fd only: also serve a second seat on this port, sharing "
                        "the loaded weights, for self-play on one GPU")
    p.add_argument("--device", default="cuda",
                   help="torch device, e.g. cuda or cuda:0 (pin the GPU with CUDA_VISIBLE_DEVICES)")
    p.add_argument("--speak-first", action="store_true")
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--voice", default=None, help="voice prompt, e.g. NATF2.pt (PersonaPlex)")
    args = p.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
