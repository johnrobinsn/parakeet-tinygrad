# Draft: report to tinygrad (GitHub Discussion or Discord)

> tinygrad has GitHub Issues disabled (Discussions are on); development chat is on Discord. Items 1–2 are simple
> enough to send as PRs; the rest as one post with the repros attached. All verified on master `cdabdcba07`
> (2026-11-22), Apple M5 / macOS 26.7, unless noted.

---

**Title:** macOS eGPU (TinyGPU) path removed in #17984; plus symbolic-shape and JIT issues found porting Parakeet ASR

Hi! I ported NVIDIA's Parakeet TDT 0.6B v2 speech recognizer to tinygrad (FastConformer encoder + TDT decoder,
https://github.com/johnrobinsn/parakeet-tinygrad). It matches NeMo on LibriSpeech (1.63% WER vs 1.64%) and runs
1.1–1.8× faster than parakeet-mlx on an M5. On an RTX 5090 in a Thunderbolt dock it's 3.6× faster at 30 s. Thanks for
the framework! Along the way I hit a few issues. Minimal repros are below and in the repo's `upstream/` folder.

### 1. macOS eGPU support was removed and the docs still point at it

`docs/tinygpu.md` and `extra/setup_tinygpu_osx.sh` use `APLRemotePCIDevice.ensure_app()`. That class was deleted in
#17984 ("remove hcq1 remote for now", 226556ddf3, 2026-09-05) along with the hcq1 remote code. #18173 ("bring back
remote") restored remote for hcq2 but not the macOS class. On master now:

- `System.list_devices` returns `(PCIDevice, x)` on macOS (unless `REMOTE` is set), so after the IOKit scan finds
  the GPU (`10de:2b85` here), opening it fails with
  `FileNotFoundError: '/sys/bus/pci/devices/10de:2b85/enable'` (and `/dev/nvidiactl` for NVKIface).
- `setup_tinygpu_osx.sh` prints "Your tinygrad is too old. Please clone the latest tinygrad", which is the wrong
  advice: latest is exactly what doesn't work.

The parent commit `33cd373ad3` works fine: RTX 5090 in an ADT-Link UT4G dock opened in 6 s (`arch=sm_120`), ran a
full ASR model and matched NeMo. Is bringing the macOS path back onto hcq2 planned? If not, could the docs pin the
last working commit in the meantime?

### 2. `extra/setup_nvcc_osx.sh`: the shim's container dies 5 minutes after it starts

The shim starts its persistent container with `sleep 300`. That's 300 s from *container start*, not since last use,
so any `nvcc` call that's running when the timer expires gets SIGKILLed (`nvcc ... returned non-zero exit status
137`). During a `JITBEAM=2` search over many kernels it reliably kills the run partway. `sleep infinity`, or
re-arming a timeout on each use, fixes it. (One-line PR if wanted.)

### 3. macOS: `HCQ_RUNTIME_DEV` defaults to `CPU:LLVM`

On macOS without an LLVM install, the first hcq2 compile fails with `failed to load library llvm: try setting
LLVM_PATH?`. `HCQ_RUNTIME_DEV=CPU:CLANG` works with the system clang. Defaulting to CLANG on macOS when LLVM isn't
found (or pointing at the fix in the error) would save people a confusing first hour. Current default:
`helpers.py: HCQ_RUNTIME_DEV = _DEV("HCQ_RUNTIME_DEV", "CPU:TCC" if linux and tcc else "CPU:LLVM")`.

### 4. Symbolic shapes: the simplifier can't prove two common identities

Both block a Conformer encoder from running with a symbolic time axis (TinyJit `Variable`):

a) **Reshape element-count check** (`repro_symbolic_reshape.py`). It's Transformer-XL's `rel_shift`:
   `x.pad((1,0)).reshape(B,H,P+1,T)[:,:,1:].reshape(B,H,T,P)` with `T = k`, `P = 2k−1`:
   ```
   ValueError: eval failed to be a single number, range is False to True in
   (((k*(k*16+-8))==(k*(k*2+-1)*8))==False)
   ```
   Both sides are 8·k·(2k−1); the products are just normalised differently.

b) **`_pool` after a strided conv** (`repro_symbolic_conv.py`): a conv on an axis that's already an expression
   (e.g. a 1×1 conv after a stride-2 conv), from `f_ = smax(1, ceildiv(o*s - d, i))`:
   ```
   ValueError: eval failed to be a single number, range is False to True in
   (((k*(max(((k*4+-1)//(k*2)), 1)*8+8)*64)==(k*(max(((k*4+-1)//(k*2)), 1)+1)*512))==False)
   ```
   `(4k−1)//(2k)` is 1 for k ≥ 1.

(Workarounds used: rel_shift as one flat slice; 1×1 convs as matmuls; stride-2 time convs as stride 1 + reshape.)

### 5. Symbolic performance: odd-length symbolic axes don't get optimised

Not a bug, but a big cliff. With `T = 8·j` symbolic, a matmul over an axis of length `2T − 1` (Transformer-XL
relative-position scores) was **12.7× slower** than the same shape with concrete T (0.41 → 5.2 ms at T = 376, BEAM=2).
Axes that are multiples of 8 cost only ~1–20% vs concrete. Presumably the optimiser can't tile or upcast an axis with
no known factors. (Worked around by rewriting the position term algebraically into a T × T matmul.)

### 6. TinyJit rejects a contiguous slice as an input (`repro_jit_slice_input.py`)

```python
jf = TinyJit(lambda h: (h @ W.T).sum().realize())
big = Tensor.rand(3, 4).realize()
jf(big[1:2].contiguous().realize())   # RuntimeError: movement op Ops.SHRINK requires shape, Ops.NOOP doesn't have one
```
A contiguous slice realizes as a view into the parent buffer; `.clone().realize()` works around it.

### 7. Two startup-cost observations (FYI)

- Capturing a symbolic-shape TinyJit of an ~800-kernel graph takes ~15 s, nearly all in Python codegen of the hcq2
  host program (`to_program` → `full_rewrite_to_sink`). Kernels and BEAM results are disk-cached but this isn't, so
  it repeats every process (and TinyJit's eager first call costs as much again). Pickling the captured TinyJit
  works well: 1.3 GB, loads in 0.5 s, and makes restarts ~1.5 s.
- `_apply_map_to_tensors` walks every live tensor on each realize: ~725 unrealized `Tensor.zeros` placeholders
  (an unloaded model) added ~13 ms to every call of a 45 ms pipeline.

### Also seen on the pre-#17984 commit (`33cd373ad3`; may be moot now)

- The macOS NVRTC-in-Docker compile server (`ghcr.io/tinygrad/cuda-arm64:v2.3`) returned an empty binary for one
  kernel (`ValueError: Buffer size too small (0 instead of at least 1408 bytes)` in `elf_loader`); `DEV=NV:CC` with
  real nvcc worked.
- One process capturing graphs for many length buckets eventually fails to allocate host memory through TinyGPU:
  `IndexError: list index out of range` in `RemotePCIDevice._rpc` ← `alloc_sysmem` ← `NVAllocator._alloc`, then
  `AttributeError: 'NVComputeQueue' object has no attribute 'hw_page'` from `__del__` while unwinding. It looks like
  a limit on sysmem mappings via the TinyGPU server. It happens after ~6 captured graphs; one graph per process works.

Happy to test fixes on the M5 + 5090 setup.
