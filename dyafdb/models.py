"""The model roster.

A model is known to the rest of the package by a short key. Everything that
differs between models at recording time lives in this table.

``protocol``
    ``"rawframe"`` models are hosted by ``python -m dyafdb.server`` and take
    their role prompt, opener flag and seed in a CONFIG message on connect.
    ``"raon"`` is Raon's own gateway, which takes the prompt as query
    parameters and exposes no seed.
``recv_timeout``
    How long the bridge waits for one 80 ms reply before substituting silence.
    Models that generate in chunks need more headroom than one frame, or their
    normal cadence is counted as a stall.
``audio_qa``
    Whether the model's audio is checked against its own text stream after
    recording (see ``dyafdb.qa``).
"""
from __future__ import annotations

MODELS: dict[str, dict] = {
    "pp": {"name": "PersonaPlex", "channel": "personaplex", "protocol": "rawframe",
           "recv_timeout": 0.5, "audio_qa": False},
    "mcpm": {"name": "MiniCPM-o", "channel": "minicpm", "protocol": "rawframe",
             "recv_timeout": 2.0, "audio_qa": False},
    "raon": {"name": "Raon", "channel": "raon", "protocol": "raon",
             "recv_timeout": 0.5, "audio_qa": True},
    "lychee": {"name": "Lychee-FD", "channel": "lychee", "protocol": "rawframe",
               "recv_timeout": 5.0, "audio_qa": True},
    # No model and no GPU: tone bursts on a schedule. For checking an
    # installation end to end, never for results.
    "mock": {"name": "Mock", "channel": "mock", "protocol": "rawframe",
             "recv_timeout": 0.5, "audio_qa": False},
}

#: channel name as written in run.json -> model key
_CHANNEL_TO_KEY = {m["channel"]: k for k, m in MODELS.items()}


def channels(a: str, b: str) -> tuple[str, str]:
    """Channel names for the two seats. Self-play seats get an ``_a``/``_b`` suffix."""
    if a == b:
        return f"{a}_a", f"{a}_b"
    return MODELS[a]["channel"], MODELS[b]["channel"]


def model_of(channel: str) -> str:
    """Model key for a channel name from run.json (``raon``, ``pp_a``, ``minicpm`` ...)."""
    base = channel[:-2] if channel.endswith(("_a", "_b")) else channel
    return _CHANNEL_TO_KEY.get(base, base)


def display(key: str) -> str:
    return MODELS[key]["name"] if key in MODELS else key
