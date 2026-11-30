# tinygrad issues found while porting Parakeet

Minimal repros against tinygrad master `7a829f31` (2026-11-21), Apple M5 / METAL. Not yet reported upstream.
Run with `HCQ_RUNTIME_DEV=CPU:CLANG` on macOS (see 4).

| # | Repro | Symptom | Workaround in this repo |
|---|---|---|---|
| 1 | `repro_jit_slice_input.py` | TinyJit input that is a contiguous slice of a larger buffer: `movement op Ops.SHRINK requires shape, Ops.NOOP doesn't have one` | `.clone().realize()` the slice |
| 2 | `repro_symbolic_reshape.py` | Symbolic reshape whose element count is the same polynomial written differently fails: `k*(k*16-8) == k*(k*2-1)*8` can't be proven | rel_shift as one flat slice |
| 3 | `repro_symbolic_conv.py` | conv after a strided conv on a symbolic axis: `_pool`'s `smax(1, ceildiv(o*s-d, i))` isn't simplified to 1 | 1×1 convs as matmuls; stride-2 time convs as stride 1 + reshape-decimate |
| 4 | (no script) | On macOS, `HCQ_RUNTIME_DEV` defaults to `CPU:LLVM`, so any HCQ path fails with `failed to load library llvm` unless LLVM is installed | default to `CPU:CLANG` before importing tinygrad |
| 5 | (perf, no script) | Capturing a TinyJit with symbolic shapes takes ~15 s for Parakeet's ~800-kernel encoder graph, nearly all in Python codegen of the hcq2 host program (`to_program` → `full_rewrite_to_sink`); it isn't disk-cached like kernels/BEAM are | skip the eager call (`jit.cnt = 1`) and pickle the captured JIT |
| 6 | (perf, no script) | `_apply_map_to_tensors` walks every live tensor on each realize: ~725 unrealized placeholder tensors added ~13 ms per call to a 45 ms pipeline | don't keep unrealized tensors alive (build modules lazily) |
