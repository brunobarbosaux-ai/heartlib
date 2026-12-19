#!/usr/bin/env bash
# Set up heartlib (rocm branch) on Linux + AMD ROCm.
#
# Validated on Radeon 8060S (gfx1151) with ROCm 7.2.1 / torch 2.14.1+rocm7.2.
# Expected to work on gfx1100 (RX 7900 XTX) with the same stack.
#
# Usage (from the repo root):
#   bash scripts/rocm/setup.sh              # venv + deps
#   bash scripts/rocm/setup.sh --download   # also fetch ~22 GB of weights
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
DOWNLOAD=0
[[ "${1:-}" == "--download" ]] && DOWNLOAD=1

export PATH="$HOME/.local/bin:$PATH"

echo "==> 1/6  uv + python 3.12"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[[ -d .venv ]] || uv venv --python 3.12 .venv
PY="$ROOT/.venv/bin/python"

echo "==> 2/6  torch 2.14.1+rocm7.2"
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/rocm7.2 \
    "torch==2.14.1+rocm7.2"

echo "==> 3/6  torchaudio 2.11.0+rocm7.2 (--no-deps; only the codec encoder uses it)"
uv pip install --python "$PY" --no-deps --index-url https://download.pytorch.org/whl/rocm7.2 \
    "torchaudio==2.11.0+rocm7.2"

echo "==> 4/6  heartlib + pinned deps"
printf 'torch==2.14.1+rocm7.2\nnumpy==2.0.2\n' > /tmp/heartlib_constraints.txt
uv pip install --python "$PY" --no-deps -e .
uv pip install --python "$PY" --no-deps \
    "torchtune==0.4.0" "torchao==0.9.0" "transformers==4.57.0" \
    "tokenizers==0.22.1" "accelerate==1.12.0" "numpy==2.0.2" \
    "tqdm==4.67.1" "vector-quantize-pytorch==1.27.15" \
    safetensors soundfile einx frozendict cffi einops
uv pip install --python "$PY" -c /tmp/heartlib_constraints.txt \
    "datasets==3.6.0" "huggingface-hub>=0.34,<1.0" sentencepiece tiktoken \
    "blobfile>=2" omegaconf psutil Pillow

echo "==> 5/6  system audio libs"
if ! command -v ffmpeg >/dev/null; then
    if command -v sudo >/dev/null && sudo -n true 2>/dev/null; then
        sudo apt-get install -y ffmpeg libsndfile1
    else
        echo "WARNING: ffmpeg not found and passwordless sudo is unavailable."
        echo "         WAV/FLAC output still works; install ffmpeg (e.g. a static"
        echo "         build in ~/.local/bin) only if you need MP3."
    fi
fi

if [[ "$DOWNLOAD" == "1" ]]; then
    echo "==> 6/6  downloading weights (~22 GB)"
    HF="$ROOT/.venv/bin/hf"
    if [[ ! -x "$HF" ]]; then
        uv pip install --python "$PY" -c /tmp/heartlib_constraints.txt "huggingface-hub[cli]>=0.34,<1.0"
    fi
    mkdir -p "$ROOT/ckpt"
    "$HF" download --local-dir "$ROOT/ckpt" 'HeartMuLa/HeartMuLaGen'
    "$HF" download --local-dir "$ROOT/ckpt/HeartMuLa-oss-3B" 'HeartMuLa/HeartMuLa-oss-3B-happy-new-year'
    "$HF" download --local-dir "$ROOT/ckpt/HeartCodec-oss" 'HeartMuLa/HeartCodec-oss-20260123'
fi

echo
echo "Done. Verify:"
echo "  $PY -c \"import torch; print(torch.__version__, torch.cuda.get_device_name(0))\""
echo "Benchmark:"
echo "  cd $ROOT && PYTORCH_HIP_ALLOC_CONF=expandable_segments:True HEARTMULA_NO_COMPILE=1 \\"
echo "    .venv/bin/python scripts/rocm/bench_gen.py --model_path ./ckpt --seconds 120 --save_path ./out_120s.wav"
