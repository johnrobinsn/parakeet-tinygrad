"""Backports for older tinygrad versions (e.g. 33cd373a, the last commit with the macOS eGPU path), applied at import.
Each is gated on detecting the old behaviour, so newer tinygrad is untouched.

- codegen/simplify.py mark_gated: compared a range's recorded bound with `.val`, which asserts when the bound is
  symbolic (an ADD of the time-axis Variable), so the symbolic-length encoder couldn't compile. Master uses `.vmax`
  and clamps with `minimum`; the same body is swapped in here (the function object stays, so tinygrad's compiled
  pattern matchers pick it up). Kernels compile in spawned worker processes, so the worker initializer applies the
  backports there too.
"""
from __future__ import annotations

import inspect


def _fix_mark_gated():
  try: from tinygrad.codegen import simplify
  except ImportError: return
  fn = getattr(simplify, "mark_gated", None)
  if fn is None or "ctx[r].val <" not in inspect.getsource(fn): return
  src = """
def mark_gated(ctx, idx):
  if len(idx.src) > 1 and idx.src[1].op is Ops.WHERE:
    x, cond = idx.src[1].get_idx(), idx.src[1].get_valid()
    guards = {r:c for v in cond.split_uop(Ops.AND) if v.op is Ops.CMPLT and (r:=v.src[0]).op is Ops.RANGE and (c:=v.src[1]).op is Ops.CONST}
  else: x, guards = idx, {}
  ctx |= {r:c.minimum(r.src[0]) for r,c in guards.items() if (r not in ctx or ctx[r].vmax < c.val)}
  ctx |= {r:r.src[0] for r in x.ranges if r not in guards}
"""
  ns: dict = {}
  exec(compile(src, simplify.__file__, "exec"), simplify.__dict__, ns)   # compiled against tinygrad's own globals
  fn.__code__ = ns["mark_gated"].__code__


_FIXES = [_fix_mark_gated]


def _init_worker():
  """tinygrad's compile/BEAM worker initializer, plus the backports: kernels are lowered in spawned worker processes,
  which import tinygrad fresh and would otherwise run the unpatched code."""
  from tinygrad.engine import worker
  _orig_init_worker()
  for fix in _FIXES: fix()


_orig_init_worker = None


def apply():
  global _orig_init_worker
  for fix in _FIXES: fix()
  try: from tinygrad.engine import worker
  except ImportError: return
  if worker._init_worker is not _init_worker:   # workers are spawned with the initializer pickled by name
    _orig_init_worker = worker._init_worker
    worker._init_worker = _init_worker
    # a pool created before this (another model compiled first) holds the original initializer, and re-pickles it when
    # it replaces a worker, which fails once the module attribute points here: retire it, the next one uses ours
    if (pool := getattr(worker, "worker_pool", None)) is not None:
      worker.worker_pool = None
      pool.close()
