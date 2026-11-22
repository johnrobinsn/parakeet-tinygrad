"""Latency vs utterance length, cold (first call at that length) and warm (best of N), on LibriSpeech test-clean.

  python scripts/bench_lengths.py tinygrad        # mode from env: PARAKEET_SYMBOLIC=1 or buckets; JITBEAM etc.
  /path/to/python-with-parakeet-mlx scripts/bench_lengths.py mlx

Picks the utterance closest to each target length, processes targets in increasing order, and writes
results/lengths_<tag>.json. "cold" includes any JIT capture / kernel search triggered by that length.
"""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os
TARGETS = [float(t) for t in os.environ.get("BENCH_TARGETS", "1.5,2.5,4,6,8,10,13,16,20,25,30").split(",")]
WARM_RUNS = 5


def pick(root: pathlib.Path):
  import soundfile as sf
  durs = {}
  for f in root.rglob("*.flac"): durs[f] = sf.info(f).duration
  return [(t, min(durs, key=lambda f: abs(durs[f] - t))) for t in TARGETS]


def main():
  backend = sys.argv[1]
  import numpy as np
  import soundfile as sf
  if backend == "tinygrad":
    from parakeet_tinygrad.model import SYMBOLIC, ParakeetTDT
    from tinygrad import Device
    from tinygrad.helpers import getenv
    model, vocab = ParakeetTDT.from_pretrained()
    sync = Device[Device.DEFAULT].synchronize
    run = lambda a: model.transcribe(a, vocab)
    dev = Device.DEFAULT.split(":")[0].lower()
    tag = f"tinygrad_{dev + '_' if dev != 'metal' else ''}{'symbolic' if SYMBOLIC else 'buckets'}_{model.dtype.name}_beam{getenv('JITBEAM', 0)}"
  elif backend == "nemo":
    import torch
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = ASRModel.restore_from(hf_hub_download("nvidia/parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo"), map_location=device).eval()
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    def run(a):
      with torch.inference_mode(): return m.transcribe([a], batch_size=1, verbose=False)[0].text
    tag = f"nemo_{device}_" + (torch.cuda.get_device_name().replace(" ", "_") if device == "cuda" else "cpu")
    run(np.zeros(16000, dtype=np.float32))
  elif backend == "onnx":
    import onnx_asr
    import onnxruntime as ort
    m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2")
    sync, run = (lambda: None), (lambda a: m.recognize(a, sample_rate=16000))
    tag = "onnxasr_" + ("cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu")
    run(np.zeros(16000, dtype=np.float32))
  else:
    import mlx.core as mx
    from huggingface_hub import hf_hub_download
    from parakeet_mlx.audio import get_logmel
    from parakeet_mlx.utils import from_config
    repo = "mlx-community/parakeet-tdt-0.6b-v2"
    cfg, w = (hf_hub_download(repo, f) for f in ("config.json", "model.safetensors"))
    m = from_config(json.load(open(cfg))); m.load_weights(w); mx.eval(m.parameters())
    sync = lambda: mx.synchronize()
    run = lambda a: m.generate(get_logmel(mx.array(a), m.preprocessor_config))[0].text
    tag = "mlx_bf16"
    run(np.zeros(16000, dtype=np.float32))  # load kernels once, as tinygrad's model load does
  rows = []
  picks = pick(ROOT / "data/LibriSpeech/test-clean")
  if "--reverse" in sys.argv: picks, tag = picks[::-1], tag + "_longfirst"  # e.g. so symbolic kernels are tuned at 30 s
  for target, path in picks:
    audio, _ = sf.read(path, dtype="float32")
    sync(); t0 = time.perf_counter(); run(audio); sync(); cold = (time.perf_counter() - t0) * 1000
    warm = []
    for _ in range(WARM_RUNS):
      sync(); t0 = time.perf_counter(); run(audio); sync(); warm.append((time.perf_counter() - t0) * 1000)
    rows.append({"target": target, "seconds": len(audio) / 16000, "file": path.name, "cold_ms": cold, "warm_ms": min(warm)})
    print(f"{tag}: {len(audio) / 16000:5.1f}s  cold {cold:8.1f} ms  warm {min(warm):7.1f} ms  RTF {min(warm) / len(audio) * 16:.4f}", flush=True)
  out = ROOT / "results" / f"lengths_{tag}.json"
  out.write_text(json.dumps(rows, indent=1))
  print("wrote", out)


if __name__ == "__main__":
  main()
