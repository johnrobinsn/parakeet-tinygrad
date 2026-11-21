"""Stride-2 conv2d on a symbolic axis, then another conv: _pool can't simplify its bookkeeping.

Expected: works (it does for a single strided conv on a bare Variable). Actual (master 7a829f31):
  ValueError: eval failed to be a single number, range is False to True in (... max(((k*2+-1)//k), 1) ...)
from _pool: f_ = smax(1, ceildiv(o*s - d, i)) with i an expression of the variable.
"""
from tinygrad import Tensor, TinyJit, Variable, nn
c1, c2 = nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.Conv2d(8, 8, 1)
base = Tensor.rand(1, 1, 256, 16).realize()
jf = TinyJit(lambda x: c2(c1(x)).realize())
for k in (10, 20, 30):
  kv = Variable("k", 2, 32).bind(k)
  print(jf(base[:, :, :kv * 8]).shape)
