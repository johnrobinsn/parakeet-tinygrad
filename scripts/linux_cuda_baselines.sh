#!/usr/bin/env bash
# CUDA baselines on a Linux + NVIDIA machine, using the same tests as the Mac/eGPU results:
#   LibriSpeech test-clean WER, latency vs length (1.5–30 s), and the 10-minute single-pass file,
# for (1) this port on tinygrad (DEV=CUDA), (2) NeMo on CUDA, (3) onnx-asr + onnxruntime-gpu.
#
#   bash scripts/linux_cuda_baselines.sh        # from the repo root; needs uv, git, curl, an NVIDIA driver + CUDA
#
# Results land in results/ (tags include the device). Not yet run by the author: expect to fix small things.
set -euo pipefail
cd "$(dirname "$0")/.."

# data
if [ ! -d data/LibriSpeech/test-clean ]; then
  mkdir -p data && curl -sSL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C data
fi
uv sync --extra eval
.venv/bin/python scripts/make_long_audio.py

# (1) tinygrad on CUDA. Native Linux, so symbolic shapes and the graph cache work.
export DEV=${TINYGRAD_DEV:-CUDA} JITBEAM=2 PARAKEET_MAX_SECONDS=40
.venv/bin/python scripts/warmup.py 40
.venv/bin/python scripts/eval_librispeech.py tinygrad --tag "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')"
.venv/bin/python scripts/bench_lengths.py tinygrad
.venv/bin/python scripts/long_audio.py tinygrad data/long/chapter_10min.wav 2
unset DEV JITBEAM PARAKEET_MAX_SECONDS

# reference environment: NeMo (CUDA torch) + onnx-asr with onnxruntime-gpu
if [ ! -x .venv-ref/bin/python ]; then
  uv venv --python 3.12 .venv-ref
  uv pip install --python .venv-ref/bin/python "nemo_toolkit[asr]" "onnx-asr[gpu,hub]" soundfile jiwer whisper-normalizer
fi

# (2) NeMo on CUDA
.venv-ref/bin/python scripts/eval_librispeech.py nemo
.venv-ref/bin/python scripts/bench_lengths.py nemo
.venv-ref/bin/python scripts/long_audio.py nemo data/long/chapter_10min.wav 2

# (3) onnx-asr on onnxruntime-gpu (AvatarVoice's Linux STT path)
.venv-ref/bin/python scripts/eval_librispeech.py onnx
.venv-ref/bin/python scripts/bench_lengths.py onnx

echo "done: see results/"
