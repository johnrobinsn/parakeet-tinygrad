"""Which of Parakeet's ops work in TinyJit with a symbolic (variable) time axis?

  python scripts/experiments/symbolic_probe.py

Each probe JITs one op over x[:, :n] with n = Variable("n", 1, MAX).bind(...), runs it at several lengths, and checks
against the same op on a concrete length. Reports PASS / FAIL (wrong values) / ERROR (exception) and how many graphs
the JIT captured (1 = one graph serves every length).
"""
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import parakeet_tinygrad  # noqa: F401,E402  (before tinygrad)

import numpy as np  # noqa: E402
from tinygrad import Tensor, TinyJit, Variable, nn  # noqa: E402

from parakeet_tinygrad.model import RelPositionMultiHeadAttention  # noqa: E402

MAX, D = 64, 32
Tensor.manual_seed(0)
dw = nn.Conv1d(D, D, 9, padding=4, groups=D, bias=False)
c2 = nn.Conv2d(1, 8, 3, stride=2, padding=1)
ln = nn.LayerNorm(D)
lin = nn.Linear(D, D)


def rel_shift(x: Tensor) -> Tensor: return RelPositionMultiHeadAttention.rel_shift(x)


PROBES = {
  # name: (fn over x of shape (1, D, T) or (1, T, D), layout)
  "linear (B,T,D)": (lambda x: lin(x), "btd"),
  "layernorm (B,T,D)": (lambda x: ln(x), "btd"),
  "softmax over T": (lambda x: x.softmax(1), "btd"),
  "self-attention scores x@x^T": (lambda x: (x @ x.transpose(1, 2)).softmax(-1) @ x, "btd"),
  "arange(T) < n mask": (lambda x: (Tensor.arange(x.shape[1]) < 5).reshape(1, -1, 1).where(x, 0.0), "btd"),
  "depthwise conv1d k=9 p=4 (B,D,T)": (lambda x: dw(x), "bdt"),
  "pad time (B,D,T)": (lambda x: x.pad((4, 4)), "bdt"),
  "strided conv2d 3x3/2 p=1 over (T,F)": (lambda x: c2(x.unsqueeze(1)), "btd"),
  "rel_shift on (1,1,T,2T-1)": (lambda x: rel_shift((x @ x.transpose(1, 2)).unsqueeze(1).pad((0, x.shape[1] - 1))), "btd"),
  "unfold framing (L) -> (frames, 8)": (lambda x: x[0, 0].unfold(0, 8, 4), "bdt"),
}


def run(name, fn, layout):
  base = Tensor.randn(1, MAX, D).realize() if layout == "btd" else Tensor.randn(1, D, MAX).realize()
  sl = (lambda t, n: t[:, :n]) if layout == "btd" else (lambda t, n: t[:, :, :n])
  jf = TinyJit(lambda x: fn(x).realize())
  try:
    for n in (40, 17, 33, 64, 9):
      out = jf(sl(base, Variable("n", 1, MAX).bind(n)))
      want = fn(sl(base, n)).numpy()
      got = out.shrink(tuple((0, s) for s in want.shape)).numpy()
      if not np.allclose(got, want, atol=1e-4, rtol=1e-4): return f"FAIL  n={n}: max err {np.abs(got - want).max():.2e}"
    return f"PASS  (captured graphs: {len(jf.captured._linears) if hasattr(jf.captured, '_linears') else '?'})"
  except Exception as e:
    return f"ERROR {type(e).__name__}: {str(e).splitlines()[0][:110]}"


if __name__ == "__main__":
  for name, (fn, layout) in PROBES.items():
    print(f"{name:40s} {run(name, fn, layout)}", flush=True)
    if "-v" in sys.argv: traceback.print_exc()
