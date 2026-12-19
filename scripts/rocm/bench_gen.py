"""HeartMuLa generation benchmark with per-phase timing (ROCm friendly).

Usage:
  python scripts/rocm/bench_gen.py --model_path ./ckpt --seconds 120 --save_path out.wav
"""

import argparse
import gc
import time

import torch

# cudnn on the HIP backend is often slower or unsupported for these ops.
torch.backends.cudnn.enabled = False

from heartlib import HeartMuLaGenPipeline


def str2dtype(v):
    return {"fp32": torch.float32, "float32": torch.float32,
            "fp16": torch.float16, "float16": torch.float16,
            "bf16": torch.bfloat16, "bfloat16": torch.bfloat16}[v.lower()]


def gpu_gb(dev):
    try:
        return torch.cuda.memory_allocated(dev) / 1024**3
    except Exception:
        return 0.0


def gpu_peak_gb(dev):
    try:
        return torch.cuda.max_memory_allocated(dev) / 1024**3
    except Exception:
        return 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./ckpt")
    p.add_argument("--version", default="3B")
    p.add_argument("--lyrics", default="./assets/lyrics.txt")
    p.add_argument("--tags", default="./assets/tags.txt")
    p.add_argument("--save_path", default="./out.wav")
    p.add_argument("--seconds", type=float, default=60.0,
                   help="clip length in seconds (sets max_audio_length_ms)")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--mula_device", default="cuda")
    p.add_argument("--codec_device", default="cuda")
    p.add_argument("--mula_dtype", default="bf16")
    p.add_argument("--codec_dtype", default="fp32")
    p.add_argument("--lazy_load", default="false")
    p.add_argument("--sdpa", default="auto", choices=["auto", "math", "fused"],
                   help="auto = heartlib ROCm default (math on ROCm); "
                        "fused = re-enable flash/mem-efficient kernels "
                        "(DEBUG ONLY: known to produce mumbled audio on ROCm)")
    a = p.parse_args()

    if a.sdpa == "math":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        print("SDPA forced to: math")
    elif a.sdpa == "fused":
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        print("SDPA forced to: fused")

    lazy = str(a.lazy_load).lower() in ("1", "true", "yes")
    mula_dev = torch.device(a.mula_device)
    codec_dev = torch.device(a.codec_device)
    ms = int(a.seconds * 1000)

    print(f"torch {torch.__version__}  hip={torch.version.hip}")
    print(f"device: {torch.cuda.get_device_name(0)}  arch={torch.cuda.get_device_capability(0)}")
    print(f"clip={a.seconds}s  mula={a.mula_dtype} codec={a.codec_dtype}  lazy={lazy}")
    print("-" * 62)

    t0 = time.perf_counter()
    pipe = HeartMuLaGenPipeline.from_pretrained(
        a.model_path,
        device={"mula": mula_dev, "codec": codec_dev},
        dtype={"mula": str2dtype(a.mula_dtype), "codec": str2dtype(a.codec_dtype)},
        version=a.version,
        lazy_load=lazy,
    )
    t_load = time.perf_counter() - t0
    print(f"[load]      {t_load:7.1f}s   allocated={gpu_gb(mula_dev):.2f}GB")

    # Call the stages manually so backbone generation and codec decode are timed
    # separately (pipe.__call__ returns None and blends them together).
    pkw, fwk, postkw = pipe._sanitize_parameters(
        max_audio_length_ms=ms, save_path=a.save_path, topk=a.topk,
        temperature=a.temperature, cfg_scale=a.cfg_scale,
    )
    if mula_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(mula_dev)

    t1 = time.perf_counter()
    model_inputs = pipe.preprocess({"lyrics": a.lyrics, "tags": a.tags}, **pkw)
    with torch.no_grad():
        model_outputs = pipe._forward(model_inputs, **fwk)
    t_backbone = time.perf_counter() - t1
    peak = gpu_peak_gb(mula_dev)
    frames = model_outputs["frames"].shape[-1]
    print(f"[backbone]  {t_backbone:7.1f}s   {frames} frames @ {frames/t_backbone:.2f} f/s")

    t2 = time.perf_counter()
    with torch.no_grad():
        pipe.postprocess(model_outputs, **postkw)
    t_codec = time.perf_counter() - t2
    print(f"[codec]     {t_codec:7.1f}s")

    t_gen = t_backbone + t_codec
    print("-" * 62)
    print(f"requested   : {a.seconds:.0f}s of audio ({frames} frames @ 12.5Hz)")
    print(f"RTF         : {t_gen / a.seconds:.2f}  (lower is better; 1.0 = realtime)")
    print(f"backbone    : {frames / t_backbone:.2f} frames/s  (12.5 = realtime)")
    print(f"peak VRAM   : {peak:.2f} GB")
    print(f"saved       : {a.save_path}")

    del pipe
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
