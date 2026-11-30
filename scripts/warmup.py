"""Pre-build the JIT graphs and the BEAM kernel cache, so the first real utterance is fast.

  JITBEAM=2 python scripts/warmup.py [max_seconds=30]

Default (symbolic) mode: one graph serves every length, so a single call warms everything. The first run on a
machine takes ~45 s on an M5 (kernel search, cached on disk). The captured graphs are pickled too, so later processes
load them in ~1.5 s. Run the app with the same JITBEAM value: it is part of the graph cache's key.
With PARAKEET_SYMBOLIC=0 (length buckets) every 2 s bucket up to max_seconds is warmed in turn (~3-4 s each per
process, plus about a minute of one-time BEAM search per bucket).
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parakeet_tinygrad.model import BUCKET_FRAMES, MAX_SECONDS, SYMBOLIC, ParakeetTDT  # noqa: E402  (before tinygrad)

import numpy as np  # noqa: E402

if __name__ == "__main__":
  max_s = float(sys.argv[1]) if len(sys.argv) > 1 else float(MAX_SECONDS)
  model, _ = ParakeetTDT.from_pretrained()
  hop = model.cfg.hop_length
  lengths = [min(max_s, MAX_SECONDS) * 100] if SYMBOLIC else range(BUCKET_FRAMES, int(max_s * 100) + BUCKET_FRAMES, BUCKET_FRAMES)
  for frames in lengths:
    audio = (np.random.default_rng(0).standard_normal(int(frames) * hop) * 0.01).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(3): model.transcribe_tokens(audio)  # buckets: eager, capture, replay (symbolic skips the eager call)
    print(f"{'all lengths' if SYMBOLIC else f'bucket {frames / 100:5.1f} s'} ready in {time.perf_counter() - t0:6.1f} s", flush=True)
