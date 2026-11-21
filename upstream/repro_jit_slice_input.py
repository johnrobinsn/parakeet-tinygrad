"""TinyJit rejects an input that is a contiguous slice (a view into a larger buffer).

Expected: works like any realized input. Actual (master 7a829f31, METAL):
  RuntimeError: movement op Ops.SHRINK requires shape, Ops.NOOP doesn't have one
Workaround: x[1:2].clone().realize()
"""
from tinygrad import Tensor, TinyJit
W = Tensor.rand(8, 4).realize()
jf = TinyJit(lambda h: (h @ W.T).sum().realize())
big = Tensor.rand(3, 4).realize()
for _ in range(3): print(jf(big[1:2].contiguous().realize()).item())
