"""Shim: the public repo's HF runtime imports `lychee_fd.models.lychee_duplex`,
which is not shipped. The same model class IS shipped, under
`Training_package/Code/Models/StepAudioDuplexV9.py` (config `model_type ==
"step_audio_2_full_duplex"`, matching the released checkpoint). Re-export it
under the names the runtime expects so the non-vLLM path can run.
"""
from .StepAudioDuplexV9 import (  # noqa: F401
    StepAudio2FullDuplex as LycheeDuplexForCausalLM,
    StepAudio2FullDuplexConfig as LycheeDuplexConfig,
)
