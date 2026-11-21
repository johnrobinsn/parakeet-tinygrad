"""Symbolic reshape: element-count check can't prove (2k-1)*k*8 == k*(2k-1)*8.

Expected: the reshape is accepted (both shapes have 8*k*(2k-1) elements). Actual (master 7a829f31):
  ValueError: eval failed to be a single number, range is False to True in (((k*(k*16+-8))==(k*(k*2+-1)*8))==False)
This is the Transformer-XL rel_shift used by Conformer encoders.
"""
from tinygrad import Tensor, TinyJit, Variable

def rel_shift(x):
  B, H, T, P = x.shape
  return x.pad((1, 0)).reshape(B, H, P + 1, T)[:, :, 1:].reshape(B, H, T, P)

base = Tensor.rand(1, 8, 64, 127).realize()
jf = TinyJit(lambda x: rel_shift(x).realize())
for k in (10, 20, 30):
  kv = Variable("k", 2, 64).bind(k)
  print(jf(base[:, :, :kv, :kv * 2 - 1]).shape)
