"""Transcribe generated clips with Whisper to check lyric intelligibility.

Usage:
  python scripts/rocm/check_audio.py out/xtx_30s.wav out/xtx_30s_fused.wav
  python scripts/rocm/check_audio.py --model openai/whisper-base out/*.wav
"""

import argparse
import sys

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--model", default="openai/whisper-small")
    a = p.parse_args()

    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32)
    model.eval()

    for f in a.files:
        x, sr = sf.read(f)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = x.astype(np.float32)
        if sr != 16000:
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        print("=" * 70)
        print(f, f"({len(x) / 16000:.1f}s)")
        for start in range(0, len(x), 16000 * 30):
            chunk = x[start:start + 16000 * 30]
            if len(chunk) < 16000:
                continue
            inp = proc(chunk, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                ids = model.generate(inp, max_new_tokens=256)
            text = proc.batch_decode(ids, skip_special_tokens=True)[0]
            print(f"  [{start // 16000:3d}s] {text}")


if __name__ == "__main__":
    sys.exit(main())
