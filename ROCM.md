# Running heartlib on AMD ROCm

Validated on **Radeon 8060S (gfx1151, Ryzen AI MAX+ 395)** and **Radeon RX 7900 XTX
(gfx1100, 24 GB)**, Linux, Python 3.12, `torch 2.14.1+rocm7.2`.

This branch (`rocm`) carries the patches needed for a working AMD setup:

| Commit | What it fixes |
|---|---|
| `Size the backbone KV cache...` / `Attend only over the filled KV cache prefix` | Upstream PR #122 (author: Kotetsu Yamamoto). ~2.8x faster backbone. |
| `Save audio via soundfile/ffmpeg instead of torchaudio` | `torchaudio.save` -> torchcodec -> CUDA `libnvrtc`, fails on ROCm. |
| `Add HEARTMULA_NO_COMPILE escape hatch...` | `torch.compile` + prefix KV cache is ~5x slower; set `HEARTMULA_NO_COMPILE=1`. |
| `Force math SDPA on ROCm...` | Fused SDPA miscomputes the local decoder on gfx1151 and gfx1100 (noisy/unintelligible vocals). |

## Prerequisites

Provided by the OS / machine (the script does **not** install these):

- Linux with a working ROCm install: amdgpu kernel driver, `/dev/kfd`, `rocm-smi`/`amd-smi`
- `git`, `curl`, and internet access (GitHub, `download.pytorch.org`, `huggingface.co`)
- ~50 GB free disk for `--download` (22 GB weights + ~8 GB venv/torch + outputs)
- optional: `ffmpeg` (MP3 output only; WAV works without it), `libsndfile1`

Installed by `scripts/rocm/setup.sh`:

- `uv` (if missing) and a Python 3.12 venv in `./.venv`
- `torch 2.14.1+rocm7.2`, `torchaudio 2.11.0+rocm7.2` (`--no-deps`)
- this repo editable (`--no-deps`) plus pinned deps: `torchtune 0.4.0`,
  `torchao 0.9.0`, `transformers 4.57.0`, `tokenizers 0.22.1`,
  `accelerate 1.12.0`, `numpy 2.0.2`, `tqdm 4.67.1`,
  `vector-quantize-pytorch 1.27.15`, `safetensors`, `soundfile`, `einx`,
  `frozendict`, `cffi`, `einops`, `datasets 3.6.0`,
  `huggingface-hub >=0.34,<1.0`, `sentencepiece`, `tiktoken`, `blobfile`,
  `omegaconf`, `psutil`, `Pillow`
- with `--download`: `HeartMuLaGen`, `HeartMuLa-oss-3B-happy-new-year`,
  `HeartCodec-oss-20260123` into `./ckpt`

## Quick start

```bash
git clone -b rocm https://github.com/brunobarbosaux-ai/heartlib.git heartlib-rocm
cd heartlib-rocm
bash scripts/rocm/setup.sh --download     # venv + deps + ~22 GB weights
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True HEARTMULA_NO_COMPILE=1 \
  .venv/bin/python scripts/rocm/bench_gen.py --model_path ./ckpt \
  --seconds 120 --save_path ./out_120s.wav
```

`bench_gen.py` prints load / backbone / codec timings, frames/s, RTF and peak VRAM.
Math SDPA is required on ROCm: `--sdpa fused` / `HEARTMULA_SDPA=fused` is a
debug-only opt-out and produces mumbled, unintelligible vocals on both gfx1151
and gfx1100 with `torch 2.14.1+rocm7.2`.

Check that the lyrics are intelligible (downloads `openai/whisper-small` on first run):

```bash
.venv/bin/python scripts/rocm/check_audio.py out/out_120s.wav
```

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
    safetensors soundfile einx frozendict cffi einops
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

## Benchmarks

Same model (HeartMuLa-oss-3B-happy-new-year + HeartCodec-oss-20260123), bf16 backbone,
fp32 codec, `HEARTMULA_NO_COMPILE=1`, `cfg_scale=1.5`, math SDPA unless noted.

| GPU | Clip | Backbone | f/s | Codec | Total | RTF | Peak VRAM |
|---|---|---|---|---|---|---|---|
| 8060S (gfx1151) | 30 s | 41.7 s | 9.02 | 46.9 s | 88.6 s | 2.95 | 14.07 GB |
| 8060S (gfx1151) | 120 s | 186.6 s | 8.04 | 118.3 s | 304.9 s | 2.54 | 14.83 GB |
| 7900 XTX (gfx1100) | 30 s | 24.0 s | 15.66 | 7.8 s | 31.8 s | 1.06 | 14.07 GB |
| 7900 XTX (gfx1100) | 120 s | 90.2 s | 16.64 | 14.9 s | 105.1 s | 0.88 | 14.83 GB |

- Codec on the XTX is ~6-8x faster than on the 8060S (960 vs ~256 GB/s, 96 vs 40 CUs).
- Load time was 16-19 s on the XTX test box (cold page cache after the 21 GB download).
- `--sdpa fused` is ~21% faster on the XTX but its audio is mumbled/unintelligible
  (confirmed on gfx1100), so it is not usable.

## Notes

- `torch 2.10.0+rocm7.1` (the only in-pin ROCm build) segfaults on every kernel
  launch on gfx1151; use `2.14.1+rocm7.2`.
- `bitsandbytes` and `torchao` are not used by inference; `torchao==0.9.0` is only
  needed because `torchtune` imports it.
- Measured on 8060S: backbone ~8-9 frames/s (12.5 = realtime), codec ~1.0x realtime,
  RTF ~2.5 for a 120 s clip, peak VRAM ~14.8 GB.
- Measured on 7900 XTX: backbone ~16-17 frames/s, codec ~0.12x realtime, RTF ~0.9 for
  a 120 s clip (faster than realtime), peak VRAM ~14.8 GB.
- Fused SDPA is broken on both gfx1151 and gfx1100 with `torch 2.14.1+rocm7.2`; math
  SDPA is the safe default on all ROCm.
