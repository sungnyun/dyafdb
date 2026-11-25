"""Audio constants and helpers shared by every full-duplex agent.

The bridge runs on the audio clock of the **Mimi** codec, which Raon-SpeechChat-9B
and PersonaPlex both use natively:

    sample rate : 24000 Hz
    frame       : 1920 samples == 80 ms
    frame rate  : 12.5 Hz
    codebooks   : 8 (Mimi)

Models with a different input rate (MiniCPM-o, Lychee-FD) resample inside their
adapter. A "frame" everywhere in this package is a 1-D float32 numpy array of
exactly ``FRAME_SIZE`` samples in the range [-1, 1]. It is the unit of audio
that passes between the two models on every tick of the conversation clock.
"""
from __future__ import annotations

import wave

import numpy as np

SAMPLE_RATE: int = 24000
FRAME_SIZE: int = 1920          # samples per 80 ms frame
FRAME_MS: float = 80.0


def silence_frame() -> np.ndarray:
    """Return one frame of silence."""
    return np.zeros(FRAME_SIZE, dtype=np.float32)


def ensure_frame(x: np.ndarray) -> np.ndarray:
    """Coerce arbitrary audio into one valid float32 frame of FRAME_SIZE samples.

    Pads with zeros if short, truncates if long, clips to [-1, 1]. This protects
    the bridge from adapters that occasionally return a chunk a few samples off
    (e.g. a codec flush).
    """
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.shape[0] < FRAME_SIZE:
        a = np.pad(a, (0, FRAME_SIZE - a.shape[0]))
    elif a.shape[0] > FRAME_SIZE:
        a = a[:FRAME_SIZE]
    return np.clip(a, -1.0, 1.0)


def frame_rms(x: np.ndarray) -> float:
    """Root-mean-square energy of a frame (used for VAD / silence detection)."""
    a = np.asarray(x, dtype=np.float32)
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a * a)))


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    """Convert float32 [-1, 1] audio to int16 PCM."""
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def write_wav(path: str, mono_or_stereo: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 audio to a WAV file.

    ``mono_or_stereo`` is either shape (N,) for mono or (N, 2) for stereo.
    """
    audio = np.asarray(mono_or_stereo, dtype=np.float32)
    if audio.ndim == 1:
        nchannels = 1
        interleaved = float_to_pcm16(audio)
    elif audio.ndim == 2 and audio.shape[1] == 2:
        nchannels = 2
        interleaved = float_to_pcm16(audio).reshape(-1)  # already (N,2) row-major -> L,R,L,R
    else:
        raise ValueError(f"expected (N,) or (N,2) audio, got shape {audio.shape}")

    with wave.open(path, "wb") as w:
        w.setnchannels(nchannels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(interleaved.tobytes())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a WAV file into mono float32, returning (audio, sample_rate)."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    if ch == 2:
        data = data.reshape(-1, 2).mean(axis=1)
    return data, sr

