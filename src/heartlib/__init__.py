import torch as _torch

# On ROCm, the fused SDPA kernels miscompute the local decoder's attention
# (codebooks 1..7) on gfx1151 with torch 2.14.1+rocm7.2: logits diverge from
# CPU (rel diff > 1.0) and the generated vocals become noisy/unintelligible.
# Forcing the math backend makes GPU output match CPU exactly.
if getattr(_torch.version, "hip", None):
    _torch.backends.cuda.enable_flash_sdp(False)
    _torch.backends.cuda.enable_mem_efficient_sdp(False)
    _torch.backends.cuda.enable_math_sdp(True)

from .pipelines.music_generation import HeartMuLaGenPipeline
from .pipelines.lyrics_transcription import HeartTranscriptorPipeline

__all__ = [
    "HeartMuLaGenPipeline",
    "HeartTranscriptorPipeline"
]