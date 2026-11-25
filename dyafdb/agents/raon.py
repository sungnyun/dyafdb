"""Raon-SpeechChat-9B full-duplex agent (WebSocket client).

Raon ships a real-time full-duplex demo whose gateway speaks the same raw-frame
binary protocol used by :mod:`dyafdb.agents.remote`, on the same
24 kHz / 1920-sample / 80 ms grid as PersonaPlex. This agent connects to that
gateway as a client.

Session params (persona, voice, sampling) are passed as query args on connect::

    wss://localhost:8082/fd-demo/ws/chat?custom_system_prompt=...&speaker_mode=...

This is not an external API call. The gateway is Raon's own server process,
launched locally on its own GPU (see docs/models.md).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlencode

from .remote import RawFrameClientAgent

# Raon's fd-demo gateway detokenizes its text channel with
# ``skip_special_tokens=False`` (worker/session.py::_decode_text_tokens), so the
# model's structural / audio-alignment scaffolding tokens arrive verbatim on the
# TEXT opcode interleaved with the actual spoken words, e.g.::
#
#     "<|audio_input_placeholder|> uh<|audio_output_placeholder|>"
#
# Those tokens are not speech and must be dropped before the text reaches a
# transcript. The list below copies the ``ALL_SPECIAL_TOKENS`` set (plus the two
# bare string constants) from Raon's ``raon_runtime/special_tokens.py``. It is
# copied so that the torch-free bridge never imports the Raon runtime. The
# gateway also inserts literal ``"\n"`` turn separators. They are left in place,
# and the recorder collapses whitespace when it assembles turns.
_RAON_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>",
    "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>",
    "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "<|audio_start|>", "<|audio_end|>", "<|speaker_embedding_placeholder|>",
    "<|audio_output_sil|>", "<|audio_output_backchannel|>",
    "<|audio_output_placeholder|>", "<|audio_input_placeholder|>",
    "<|audio_output_pad|>", "<|audio_output_end_pad|>",
    "<|audio_placeholder|>", "<audio>",
)
# Longest-first so escaped alternation never matches a prefix of another token.
_RAON_SPECIAL_RE = re.compile(
    "|".join(re.escape(t) for t in sorted(_RAON_SPECIAL_TOKENS, key=len, reverse=True))
)


@dataclass
class RaonConfig:
    host: str = "localhost"
    port: int = 8082
    path: str = "/fd-demo/ws/chat"
    use_ssl: bool = True
    system_prompt: str | None = None     # -> custom_system_prompt
    # Voice: "default" pins the model's fixed default speaker embedding (the
    # gateway also defaults to this), so Raon's voice is the same across runs.
    speaker_mode: str | None = "default"
    prompt_language: str = "en"
    # Raon's official full-duplex sampling config (config/duplex_infer.yaml in
    # the Raon-Speech repo: do_sample=true, temperature=0.9, top_p=0.95,
    # top_k=66). The SGLang gateway has no seed parameter, so Raon's streaming
    # path cannot be seeded. The offline raon.duplex_generate path, which takes
    # --seed, is not used here.
    temperature: float = 0.9
    top_k: int = 66
    top_p: float = 0.95
    recv_timeout: float = 0.5


class RaonWebSocketAgent(RawFrameClientAgent):
    #: Raon's gateway closes a session that has received no audio for about
    #: 15 s (`reason=idle_timeout` in its log). The bridge reads this to open
    #: this session last (see DuplexBridge._start_agents).
    session_idle_timeout: float | None = 15.0

    def __init__(self, name: str = "Raon", *, config: RaonConfig | None = None,
                 speak_first: bool = False) -> None:
        cfg = config or RaonConfig()
        self.cfg = cfg
        scheme = "wss" if cfg.use_ssl else "ws"
        base = f"{scheme}://{cfg.host}:{cfg.port}{cfg.path}"
        super().__init__(name, base, speak_first=speak_first,
                         recv_timeout=cfg.recv_timeout)

    def _build_uri(self) -> str:
        cfg = self.cfg
        params: dict = {
            "prompt_language": cfg.prompt_language,
            "temperature": cfg.temperature,
            "top_k": cfg.top_k,
            "top_p": cfg.top_p,
        }
        # Raon's start-turn mode is carried by the canonical `prompt` key
        # (resolve_speak_first parses ":speak-first"/":listen-first").
        params["prompt"] = (
            "eng:full_duplex:speak-first" if self.speak_first else "eng:full_duplex:listen-first"
        )
        if cfg.system_prompt:
            params["custom_system_prompt"] = cfg.system_prompt
            # The gateway only honors custom_system_prompt when the style is
            # "custom". Its default style, "generic", drops the prompt without
            # notice (build_system_prompt in proto/prompt_map.py), and Raon then
            # acts as a generic helpful assistant.
            params["system_prompt_style"] = "custom"
        if cfg.speaker_mode:
            params["speaker_mode"] = cfg.speaker_mode
        return f"{self.uri}?{urlencode(params)}"

    def _clean_text(self, text: str) -> str:
        """Strip Raon's special tokens, keeping the spoken text between them."""
        return _RAON_SPECIAL_RE.sub("", text)
