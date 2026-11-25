"""DyaFDB: dyadic evaluation of full-duplex dialogue models.

Two full-duplex speech models are wired to each other and talk under a task.
The package records the conversation, measures turn-taking from the audio, and
scores the task.

    FullDuplexAgent, StepOutput   the contract a model adapter implements
    DuplexBridge, BridgeResult    the loop that connects two agents
"""
from .agent import FullDuplexAgent, StepOutput
from .audio import FRAME_SIZE, SAMPLE_RATE
from .bridge import BridgeResult, DuplexBridge

__version__ = "0.1.0"

__all__ = [
    "FullDuplexAgent",
    "StepOutput",
    "DuplexBridge",
    "BridgeResult",
    "SAMPLE_RATE",
    "FRAME_SIZE",
]
