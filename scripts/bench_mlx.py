"""Baseline: parakeet-mlx on the same clip. Run with an interpreter that has parakeet-mlx installed:
  /path/to/python scripts/bench_mlx.py samples/hello.wav [repo] [--q8]
"""
import json, sys, time, wave

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import hf_hub_download
from parakeet_mlx.audio import get_logmel
from parakeet_mlx.utils import from_config

path, repo = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "mlx-community/parakeet-tdt-0.6b-v2")
q8 = "--q8" in sys.argv
with wave.open(path) as w: audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
cfg, weights = (hf_hub_download(repo, f) for f in ("config.json", "model.safetensors"))
model = from_config(json.load(open(cfg)))
if q8: nn.quantize(model.encoder, group_size=64, bits=8)
model.load_weights(weights); mx.eval(model.parameters())
times = []
for _ in range(8):
  t0 = time.perf_counter()
  mel = get_logmel(mx.array(audio), model.preprocessor_config)
  feats, lens = model.encoder(mel); mx.eval(feats)
  t1 = time.perf_counter()
  res = model.decode(feats, lens)[0][0]
  t2 = time.perf_counter()
  times.append(((t1 - t0) * 1000, (t2 - t1) * 1000))
  text = "".join(t.text for t in res).strip()
best = np.min(np.array(times[2:]), axis=0)
print(f"parakeet-mlx {repo}{' q8' if q8 else ''}: mel+encoder {best[0]:.1f} ms  decode {best[1]:.1f} ms  total {best.sum():.1f} ms  text={text!r}")
