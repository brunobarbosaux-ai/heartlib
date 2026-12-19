# Running heartlib on AMD ROCm

Validated on **Radeon 8060S (gfx1151, Ryzen AI MAX+ 395)**, Linux, ROCm 7.2.1,
Python 3.12, `torch 2.14.1+rocm7.2`.

This branch (`rocm`) carries the patches needed for a working AMD setup:

| Commit | What it fixes |
|---|---|
| `Size the backbone KV cache...` / `Attend only over the filled KV cache prefix` | Upstream PR #122 (author: Kotetsu Yamamoto). ~2.8x faster backbone. |
| `Save audio via soundfile/ffmpeg instead of torchaudio` | `torchaudio.save` -> torchcodec -> CUDA `libnvrtc`, fails on ROCm. |
| `Add HEARTMULA_NO_COMPILE escape hatch...` | `torch.compile` + prefix KV cache is ~5x slower; set `HEARTMULA_NO_COMPILE=1`. |
| `Force math SDPA on ROCm...` | Fused SDPA miscomputes the local decoder on gfx1151 (noisy/unintelligible vocals). |

## Quick start

```bash
git clone -b rocm git@github.com:brunobarbosaux-ai/heartlib.git heartlib-rocm
cd heartlib-rocm
bash scripts/rocm/setup.sh --download     # venv + deps + ~22 GB weights
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True HEARTMULA_NO_COMPILE=1 \
  .venv/bin/python scripts/rocm/bench_gen.py --model_path ./ckpt \
  --seconds 120 --save_path ./out_120s.wav
```

`bench_gen.py` prints load / backbone / codec timings, frames/s, RTF and peak VRAM.
Use `--sdpa fused` to test whether the fused kernels work on your ROCm arch
(gfx1100 may not need the math workaround; gfx1151 does).

## Manual setup

```bash
uv venv --python 3.12 .venv
PY=.venv/bin/python

uv pip install --python $PY --index-url https://download.pytorch.org/whl/rocm7.2 \
    "torch==2.14.1+rocm7.2"
uv pip install --python $PY --no-deps --index-url https://download.pytorch.org/whl/rocm7.2 \
    "torchaudio==2.11.0+rocm7.2"

uv pip install --python $PY --no-deps -e .
printf 'torch==2.14.1+rocm7.2\nnumpy==2.0.2\n' > /tmp/constraints.txt
uv pip install --python $PY --no-deps \
    "torchtune==0.4.0" "torchao==0.9.0" "transformers==4.57.0" \
    "tokenizers==0.22.1" "accelerate==1.12.0" "numpy==2.0.2" \
    "tqdm==4.67.1" "vector-quantize-pytorch==1.27.15" \
    safetensors soundfile einx frozendict cffi
uv pip install --python $PY -c /tmp/constraints.txt \
    "datasets==3.6.0" "huggingface-hub>=0.34,<1.0" sentencepiece tiktoken \
    "blobfile>=2" omegaconf psutil Pillow

# weights (~22 GB)
hf download --local-dir ./ckpt 'HeartMuLa/HeartMuLaGen'
hf download --local-dir ./ckpt/HeartMuLa-oss-3B 'HeartMuLa/HeartMuLa-oss-3B-happy-new-year'
hf download --local-dir ./ckpt/HeartCodec-oss 'HeartMuLa/HeartCodec-oss-20260123'
```

## Run

```bash
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export HEARTMULA_NO_COMPILE=1
python ./examples/run_music_generation.py \
    --model_path=./ckpt --version=3B \
    --cfg_scale 1.5 --max_audio_length_ms 120000 \
    --save_path ./assets/output.wav
```

`--cfg_scale 1.5` (the README/paper default; the example script defaults to 3.0).
`.wav`/`.flac`/`.ogg` are written directly; `.mp3` goes through `ffmpeg`.

## Notes

- `torch 2.10.0+rocm7.1` (the only in-pin ROCm build) segfaults on every kernel
  launch on gfx1151; use `2.14.1+rocm7.2`.
- `bitsandbytes` and `torchao` are not used by inference; `torchao==0.9.0` is only
  needed because `torchtune` imports it.
- Measured on 8060S: backbone ~8-9 frames/s (12.5 = realtime), codec ~1.0x realtime,
  RTF ~2.5 for a 120 s clip, peak VRAM ~14.8 GB.
