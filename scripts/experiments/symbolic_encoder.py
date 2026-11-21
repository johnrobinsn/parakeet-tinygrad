"""Experiment: the whole encoder under one TinyJit with a symbolic number of mel frames.

  python scripts/experiments/symbolic_encoder.py

Runs mel[:, :n] for several n through one JIT'd encoder (no padding, no masks) and compares each against the eager,
concrete-length encoder. Prints max relative error and how many graphs the JIT captured.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import parakeet_tinygrad  # noqa: F401,E402  (before tinygrad)

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor, TinyJit, Variable  # noqa: E402

from parakeet_tinygrad.model import ParakeetTDT  # noqa: E402

MAX_FRAMES = 3000  # 30 s


def main():
  model, _ = ParakeetTDT.from_pretrained()
  model._ensure_weights()  # uses the eager encoder (on a graph-cache hit the modules aren't built)
  rng = np.random.default_rng(0)
  mel_full = Tensor(rng.standard_normal((1, MAX_FRAMES, model.cfg.n_mels)).astype(np.float32)).cast(model.dtype).realize()
  jit = TinyJit(lambda m: model.encoder(m).realize())
  for n in (576, 320, 832, 576, 2048, 128):  # multiples of 64 mel frames = 8 encoder frames
    sym = mel_full[:, :Variable("j", 1, MAX_FRAMES // 64).bind(n // 64) * 64]
    times = []
    for _ in range(4):
      Device[Device.DEFAULT].synchronize(); t0 = time.perf_counter()
      out = jit(sym)
      Device[Device.DEFAULT].synchronize(); times.append((time.perf_counter() - t0) * 1000)
    dt = min(times)
    want = model.encoder(mel_full[:, :n]).float().numpy()
    got = out.shrink(tuple((0, s) for s in want.shape)).float().numpy()
    err = np.abs(got - want).max() / np.abs(want).max()
    print(f"n={n:5d} frames -> {want.shape[1]:4d} enc frames  {dt:8.1f} ms  max rel err {err:.2e}", flush=True)
  print("captured graphs:", len(jit.captured._linears) if jit.captured is not None and hasattr(jit.captured, "_linears") else "?")


if __name__ == "__main__":
  main()
