"""The bridge and the server protocol, with mock agents. No weights, no GPU."""
import asyncio
import os

import numpy as np
import websockets

from dyafdb.agents.mock import ConversationalMockAgent
from dyafdb.agents.remote import RawFrameClientAgent
from dyafdb.audio import FRAME_SIZE, ensure_frame, read_wav, silence_frame
from dyafdb.bridge import DuplexBridge
from dyafdb.server import _serve_connection


def test_frame_shapes():
    assert silence_frame().shape == (FRAME_SIZE,)
    assert ensure_frame(np.zeros(10)).shape == (FRAME_SIZE,)
    assert ensure_frame(np.zeros(9999)).shape == (FRAME_SIZE,)


def test_in_process_conversation(tmp_path):
    a = ConversationalMockAgent("A", speak_first=True, voice_freq=180.0, turns=3)
    b = ConversationalMockAgent("B", voice_freq=240.0, turns=3, seed=7)
    bridge = DuplexBridge(a, b, max_seconds=20.0, silence_timeout=3.0)
    result = asyncio.run(bridge.run())
    assert result.frames > 0
    assert result.stop_reason in ("mutual_silence", "max_seconds")
    assert len(result.transcript) > 0
    paths = bridge.save(str(tmp_path / "conv"))
    for key in ("stereo", "mix", "transcript"):
        assert os.path.exists(paths[key])
    _, sr = read_wav(paths["stereo"])
    assert sr == 24000


def test_lead_in_mutes_the_follower():
    a = ConversationalMockAgent("A", speak_first=True, turns=3)
    b = ConversationalMockAgent("B", speak_first=True, turns=3, seed=1)
    bridge = DuplexBridge(a, b, max_seconds=4.0, silence_timeout=None,
                          leader=0, lead_in_seconds=1.6)
    asyncio.run(bridge.run())
    left, right = bridge.recorder.channels()
    lead = 20 * FRAME_SIZE                      # 1.6 s
    assert np.abs(left[:lead]).max() > 0
    assert np.abs(right[:lead]).max() == 0


def test_server_client_roundtrip():
    async def scenario():
        servers = []
        for port, freq, first in ((18731, 180.0, True), (18732, 240.0, False)):
            agent = ConversationalMockAgent(f"srv{port}", speak_first=first,
                                            voice_freq=freq, turns=3)
            await agent.start()

            async def handler(ws, agent=agent):
                await _serve_connection(agent, ws)
            servers.append(await websockets.serve(handler, "localhost", port, max_size=None))
        a = RawFrameClientAgent("A", "ws://localhost:18731", speak_first=True)
        b = RawFrameClientAgent("B", "ws://localhost:18732")
        bridge = DuplexBridge(a, b, max_seconds=10.0, silence_timeout=3.0)
        result = await bridge.run()
        for srv in servers:
            srv.close()
            await srv.wait_closed()
        assert result.frames > 0
        assert a.substituted_frames == 0 and b.substituted_frames == 0
    asyncio.run(scenario())
