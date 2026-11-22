# Blog notes: Parakeet TDT in tinygrad

Running log of findings, numbers and gotchas, for the write-up. Newest results at the bottom of each section.

## Setup

- Machine: MacBook Pro, Apple M5 (base), 32 GB, macOS 26.7.
- tinygrad pinned to master `7a829f31` (2026-11-21); the 0.14.0 release is three months older.
- Model: `nvidia/parakeet-tdt-0.6b-v2` (CC-BY-4.0), the original `.nemo` checkpoint, fp32.
- Reference: NeMo (`nemo_toolkit[asr]`) in a separate venv, CPU, fp32. Used only to dump golden tensors.
- Baseline: parakeet-mlx 0.7.0 (`mlx-community/parakeet-tdt-0.6b-v2`, bf16) on the same Mac and clip.

## The model in one paragraph

128-bin log-mel at 100 Hz → 8× conv subsampling (one 3×3 conv, then two depthwise-separable 3×3/2 blocks) → 24
FastConformer layers (d=1024, 8 heads; macaron half-step FFNs, Transformer-XL relative-position attention,
depthwise conv k=9 + BatchNorm + GLU) → TDT decoder. TDT = RNN-T where the joint network predicts a token *and* how
many encoder frames to skip (0–4). The prediction net is a 2-layer LSTM(640); the joint is two linears + ReLU + a
1030-way output (1024 tokens + blank + 5 durations).

## Loading weights without torch

- A `.nemo` file is an uncompressed tar: `model_config.yaml`, `model_weights.ckpt` (a torch zip checkpoint) and
  SentencePiece files. `tinygrad.nn.state.tar_extract` + `torch_load` read it directly from disk: no torch, no NeMo.
- Mirroring NeMo's module names makes `load_state_dict(strict=True)` work with zero renaming (725 tensors), including
  BatchNorm's `num_batches_tracked`.
- The checkpoint carries the preprocessor's STFT window and mel filterbank (`preprocessor.featurizer.window`/`fb`),
  so librosa isn't needed either and the front-end matches NeMo exactly.
- Gotcha: `get_state_dict` walks *every* attribute, private ones included. A cached DFT matrix or a `TinyJit` stored
  on a module becomes a "missing key" under strict loading. Keep them off the module or create them after loading.

## The audio front-end: match NeMo, not parakeet-mlx

parakeet-mlx's log-mel differs from NeMo's in four places:

| | NeMo (`FilterbankFeatures`) | parakeet-mlx |
|---|---|---|
| Window | symmetric Hann (`periodic=False`) | periodic Hann |
| STFT padding | centred, zero (`pad_mode="constant"`) | centred, reflect |
| Magnitude | √(re² + im²) | \|re\| + \|im\| |
| Log guard | log(x + 2⁻²⁴) | log(x + 1e-5) |

The model is robust to it (parakeet-mlx transcribes fine), but for parity we follow NeMo. Other NeMo details:
- Pre-emphasis 0.97; no dither at inference.
- `seq_len = L // hop`, one fewer than the centred STFT produces. The last frame is zeroed and excluded from the
  per-feature mean/std, and the std uses the unbiased (n−1) denominator.
- Because that dropped frame is zero, truncating the mel to `seq_len` frames gives the encoder identical inputs.

tinygrad has no FFT, so the STFT is framing via `Tensor.unfold` plus a DFT-as-matmul against a (512 × 514)
[cos | −sin] basis. At 257 bins this costs almost nothing.

## Parity (vs NeMo fp32 on CPU)

Test clip: `say` TTS, 5.42 s, "The quick brown fox … Parakeet is now running on tinygrad." Both NeMo and the port
transcribe the last word as "Tenogrid": the model's error, reproduced faithfully.

| Stage | Max relative error (Metal, fp32) |
|---|---|
| Log-mel | 6.0e-5 |
| Encoder output (from NeMo's mel) | 7.6e-7 |
| Tokens / text | identical |

## tinygrad gotchas hit along the way

1. **LLVM needed on macOS by default.** tinygrad master compiles small host-side runtime helpers with
   `HCQ_RUNTIME_DEV=CPU:LLVM` on macOS, failing with "failed to load library llvm". `HCQ_RUNTIME_DEV=CPU:CLANG` uses the
   system clang. The package sets this default before tinygrad is imported.
2. **TinyJit and sliced inputs.** Passing `x[i:i+1].contiguous().realize()` to a JIT'd function fails with
   `movement op Ops.SHRINK requires shape, Ops.NOOP doesn't have one`. A contiguous slice realizes as a view into the
   parent buffer. `.clone().realize()` gives the input its own buffer. Minimal repro in the session log; worth an
   upstream issue.
3. **JIT outputs are reused buffers.** Anything kept across calls (the LSTM state) must be copied (`clone()`) or the
   next call overwrites it.

## Performance log (M5, 5.42 s clip, warm)

| Step | Features | Encoder | Decode | Total |
|---|---|---|---|---|
| parakeet-mlx bf16 (baseline) | 35.7 (with encoder) | — | 35.4 | **71.2** |
| parakeet-mlx q8 encoder (AvatarVoice config) | 43.4 (with encoder) | — | 44.1 | 87.5 |
| tinygrad, eager everything | 17 | 337 | 250 | 604 |
| tinygrad, encoder JIT, default kernels | — | 123 | — | — |
| tinygrad, encoder JIT + `JITBEAM=2` | — | **42** | — | — |

The eager encoder spends most of its time in Python scheduling ~750 kernels per call. TinyJit replays the kernel list;
BEAM search (one-off, 54 s for this shape, cached on disk) found kernels 3× faster than the defaults.

### Round 2: length buckets, an on-device decoder, bf16

Numbers below are `scripts/bench.py` best-of-runs, `JITBEAM=2` unless noted, end-to-end `transcribe_tokens` time.

| Change | Features + encoder | Decode | End-to-end |
|---|---|---|---|
| Buckets + masks, on-device decode (16 steps/call), fp32, default kernels | 240 | 25 | 266 |
| … + `JITBEAM=2` | 51 | 23 | 77 |
| … + bf16 encoder | 41 | 23 | 66 |
| … + 8 steps/call | 41 | 19 | 63 |
| … + fused prediction-net tables | 38 | 18 | 57 |
| … + bf16 decoder tables | 38 | **8** | **47** |
| parakeet-mlx bf16 (baseline) | 36 | 35 | 71 |

**Length buckets.** TinyJit needs fixed shapes, and utterance lengths vary. Audio is zero-padded up to a multiple of 2 s
and masked the way NeMo masks a padded batch:
- pre-emphasised samples past the length are zeroed;
- mean/std use only valid frames, and padded frames are set to 0;
- attention keys past the encoder length get −10000 (NeMo's value);
- the conv module zeroes padded frames before its depthwise conv (k=9 would otherwise leak padding into valid frames).

Valid lengths enter the graph as tensors, so one JIT (and one BEAM search) serves every length in a bucket. Relative
position encodings depend only on i−j, so the padded encoder gives the same outputs for valid frames. Tokens are
identical to the unpadded run.

**Decoding on the device.** Greedy TDT is a data-dependent loop: emit a token or a blank, then skip 0–4 frames. The
first version ran one JIT'd step per host iteration with two `.item()` syncs (2.5 ms/step). The rewrite keeps the whole
NeMo rule on the GPU: frame pointer `t`, the per-frame symbol counter (`max_symbols=10`, then force a step), the LSTM
state and the last token are device tensors updated with `where`. A JIT'd chunk runs N steps and returns
(token|−1, frame, skip) rows plus the final `t`, so the host syncs once per chunk. Steps past the end are no-ops.

Fewer steps per chunk turned out *faster* (8 beat 16, 32 and 64). The host sync is cheap; what costs is GPU time per
step, and a large chunk wastes steps after the last frame. Per step (~16 kernels), the cost is reading the
prediction-net weights: 2 LSTM layers × (W_ih + W_hh) of 640×2560 plus the joint, ~30 MB of fp32 per step.
Hence:
- **Fused tables.** Layer 0's input gates depend only on the token, so `embed @ W_ihᵀ + biases` is precomputed as a
  1025×2560 table and looked up by row. Layer 1 does one `[x|h] @ [W_ih|W_hh]ᵀ` matmul instead of two.
- **bf16 tables** halve the bytes per step: decode 18 → 8 ms, still token-identical to NeMo on this clip (WER check
  over LibriSpeech below).

**bf16 vs fp16.** At first fp16 overflowed and produced an empty transcript, while bf16 (fp32's exponent range)
matched NeMo. The un-JIT'd parity path stayed correct in fp16 only because NeMo's fp32 mel promoted the math back to
fp32. Tracing per-layer magnitudes showed the residual stream peaking at ~1.9e3, well inside fp16's 65504. Its square
in the LayerNorm variance (~3.6e6) is not. Running the five LayerNorms per layer in fp32 (cast in, cast out) fixes it.
fp16 is then slightly faster than bf16 in the encoder on the M5 (36.6 vs 40.6 ms; decode ~8–9 ms either way).

Bug found by the LibriSpeech run: a bucket of `Tb` frames must hold `Tb·hop + hop − 1` samples, not `Tb·hop`. An
utterance of exactly `Tb` frames plus up to 159 samples otherwise overflows the bucket, and those samples still
feed the last frame's window.

## Accuracy: LibriSpeech test-clean

All 2,620 utterances (5.40 h). WER uses the Whisper English normaliser, as the Open ASR Leaderboard does
(`scripts/eval_librispeech.py`).

| System | WER |
|---|---|
| NVIDIA model card (Open ASR Leaderboard) | 1.69% |
| NeMo, fp32, CPU (our run of the reference) | 1.64% |
| tinygrad, bf16 encoder + bf16 decoder tables, Metal | **1.62%** |

All precisions, same 2,620 utterances:

| tinygrad (Metal, buckets) | WER | Identical to NeMo (raw) | Identical (normalised) | WER vs NeMo's output |
|---|---|---|---|---|
| fp32 | 1.62% | 2548 | 2611 | 0.02% |
| fp16 encoder (LayerNorm in fp32) + fp16 decoder tables | 1.63% | 2539 | 2611 | 0.02% |
| bf16 encoder + bf16 decoder tables | 1.62% | 2358 | 2579 | 0.10% |

Symbolic mode (one graph for all lengths, sincos relative positions, `PARAKEET_MAX_SECONDS=40` so test-clean's
nine >30 s utterances fit):

| tinygrad (Metal, symbolic) | WER | Identical to NeMo (raw) | Identical (normalised) | WER vs NeMo's output | RTF incl. warm-up |
|---|---|---|---|---|---|
| fp16 + fp16 tables (**the default**) | 1.63% | 2537 | 2611 | 0.02% | 0.015 |
| bf16 + bf16 tables | 1.62% | 2386 | 2580 | 0.10% | 0.017 |

So the sincos rewrite of the position term costs nothing in accuracy at scale, and the whole 5.4 h test set takes
~5 minutes including warm-up.

Length sweep of the default (symbolic, fp16), warm, vs parakeet-mlx bf16:

| Clip | 1.5 s | 2.5 | 4.0 | 6.0 | 8.0 | 10.0 | 13.0 | 16.0 | 20.0 | 25.1 | 30.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tinygrad (ms) | 24.6 | 25.4 | 35.8 | 49.7 | 63.9 | 77.5 | 102.4 | 127.2 | 160.1 | 213.5 | 248.6 |
| parakeet-mlx (ms) | 39.6 | 45.1 | 56.0 | 76.2 | 91.8 | 100.9 | 131.9 | 178.0 | 192.3 | 272.3 | 283.5 |
| speed-up | 1.61× | 1.78× | 1.56× | 1.53× | 1.44× | 1.30× | 1.29× | 1.40× | 1.20× | 1.28× | 1.14× |

- **fp16 is as faithful to NeMo as fp32**; bf16 drifts ~5× more (mostly punctuation and casing). fp16 keeps three
  more mantissa bits, and with the LayerNorms in fp32 its range is no problem. fp16 is also a touch faster in the
  encoder on the M5, so **fp16 is the better default**.
- Even fp32 on Metal isn't bit-identical to NeMo on the CPU (72 raw differences): GPU fp32 matmuls round differently
  (the MLX port saw ~1e-3 relative error on M5 fp32 GPU matmuls), and near-tie argmaxes can flip a token.

## Cold start vs steady state (the honest caveat)

tinygrad's speed comes from specialising kernels to exact shapes, and that has a cost the first time a shape appears:

| Cost | When | Measured (M5) |
|---|---|---|
| JIT capture (trace + schedule ~750 kernels) | once per length bucket *per process* | ~3–4 s on the first utterance in the bucket |
| BEAM search (`JITBEAM=2`) | once per bucket *per machine*, cached on disk | ~55–75 s for the 6 s bucket |
| Default (un-searched) kernels | if you skip BEAM | ~5× slower encoder (266 vs 47 ms end-to-end) |

parakeet-mlx has none of this. It does not chunk (`transcribe(chunk_duration=None)` by default) and never uses
`mx.compile`; MLX dispatches precompiled Metal kernels whose sizes are runtime arguments, so a new length costs
nothing extra. Checked by timing first vs second calls on unseen lengths (3.1–19.9 s): no first-call penalty. MLX
pays instead on *every* call: the Python graph is rebuilt each time and the decode loop syncs every step, which is
why its decoder is 4× slower.

So:
- **Steady state** (a long-running server, lengths recurring): tinygrad wins, 45–50 vs 71 ms.
- **Cold / unseen length**: MLX wins outright. tinygrad needs warm-up (`scripts/warmup.py`): ~1 min of capture per
  restart for 15 buckets (2–30 s), plus ~15–20 min of one-time BEAM search per machine.

This is the general price of compile-for-speed, not a tinygrad quirk. AvatarVoice's own CUDA path pays it with
PyTorch: `torch.compile(mode="reduce-overhead")` takes ~82 s at startup (AOTInductor experiments got that to 42 s),
and needed fixes for dynamo specialising on `start_pos`. TensorRT needs per-shape optimisation profiles.

Where it could go:
1. **Symbolic shapes.** `TinyJit` accepts `Variable("n", lo, hi).bind(n)` as a dimension; tinygrad's LLM app uses it
   for the KV-cache length. `test/runtime/test_symbolic_jit.py` covers elementwise ops, matmul, attention, cat, pad,
   slice, mean and var, but no convolutions. Parakeet needs strided conv2d (subsampling) and depthwise conv1d with a
   variable time axis. Experiment below.
2. **Persisting captured graphs across processes.** Kernels and BEAM results are cached on disk; the captured JIT is
   not. Recent compile work in tinygrad (PR #19464 "Tensor.compile: compile exports before binding externs", "prep
   for eager compile") may head that way. That's an inference from the PRs, not a stated roadmap.
3. **Fewer buckets**, sized for a voice agent's 1–10 s utterances.

## Experiment: symbolic shapes (one JIT for every length)

Goal: replace length buckets with a variable time axis, `audio[:Variable("blocks", 1, max).bind(b) * block]`, so one
captured graph and one BEAM search serve every utterance.

**Op-by-op probe** (`scripts/experiments/symbolic_probe.py`). With a bare `Variable` as the time axis, these work in TinyJit as one
graph: linear, LayerNorm, softmax over T, attention, `arange(T) < n` masks, depthwise conv1d (k=9), a strided conv2d,
and the rel_shift pad/reshape. `unfold` fails ("eval failed … (n<8)"): it can't prove the length ≥ the window. Giving
the variable a lower bound large enough fixes it.

**The full encoder hit three walls.** The common cause: every tinygrad shape check is an `==`/`<` on symbolic
expressions, and the simplifier must prove it for *all* values in the variable's range.
1. **Strided convs**: `_pool` computes `smax(1, ceildiv(o*s - d, i))`. With i = (n−1)//2+1 after the first stride-2
   conv, it can't prove that's 1. Making the length a multiple of 8 (`k*8`) wasn't enough either: `(k*2-1)//k`.
2. **1×1 convs on an expression-shaped axis** (time = 2k) hit the same `_pool` bookkeeping. Fix: a 1×1 conv *is* a
   matmul over channels, so `pointwise()` does `x.transpose(c, -1) @ W.T`. Stride-2 convs became stride 1 in time
   (stride 2 in frequency) followed by `reshape(T//2, 2)[..., 0]`. Same math.
3. **rel_shift's second reshape**: the element-count check `k*(16k−8) == k*(2k−1)*8` fails, though both sides are
   8k(2k−1). The simplifier normalises the two products differently. Fix: do the shift as one flat slice (after
   padding, out[i, j] is flat element T + i·(2T−1) + j). Worth reporting upstream with that one-line repro.
Also the relative positional encoding became a slice of one precomputed 2·5000−1 table (NeMo's `pos_emb_max_len`).

All three rewrites are exact. The concrete-shape parity tests still pass (encoder 7.6e-7), and the symbolic encoder
matches the concrete one within ~1e-6 in fp32, across 120–2000 frames, with **1 captured graph**.

**Speed: the granularity of the variable matters a lot** (bf16, encoder only, M5):

| Variable | Kernels | 5.4–5.8 s clip | 20 s clip |
|---|---|---|---|
| fixed shape (600-frame bucket), for reference | BEAM | ~39 ms | — |
| mel frames = 8·k | default | 328 ms | 1779 ms |
| mel frames = 8·k | BEAM | 160 ms | 605 ms |
| **mel frames = 64·j** (8 encoder frames per step) | BEAM | **46 ms** | 161 ms |

With T' = k encoder frames, the big matmuls have a symbolic M dimension and the optimiser can't tile/upcast it.
With T' = 8·j every time axis is a multiple of 8, and BEAM finds kernels within ~15% of the fixed-shape ones.
Padding is at most 64 frames (0.64 s), masked exactly like the buckets.

Integrated as `PARAKEET_SYMBOLIC=1`: a 30 s audio buffer is preallocated, each utterance is copied in, and the
front-end + encoder graph and the decode graph both take the variable-length slice. Tokens are identical to NeMo on
the test clip (bf16). Cold-start and length-sweep numbers below.

## Latency vs length (LibriSpeech utterances, M5, bf16, warm unless noted)

`scripts/bench_lengths.py`: the utterance closest to each target length, warm = best of 5. Runs one at a time on an
otherwise idle machine. tinygrad runs use `JITBEAM=2`, `PARAKEET_DECODER_DTYPE=bfloat16`, `PARAKEET_CHUNK=8`.

| Clip | parakeet-mlx | tinygrad buckets (2 s) | tinygrad symbolic (tuned on first call = 1.5 s) |
|---|---|---|---|
| 1.5 s | 39.6 ms | **25.9** | 27.3 |
| 2.5 s | 45.1 | 34.9 | **30.6** |
| 4.0 s | 56.0 | **36.4** | 44.7 |
| 6.0 s | 76.2 | **49.4** | 61.8 |
| 8.0 s | 91.8 | **63.7** | 80.2 |
| 10.0 s | 100.9 | **87.6** | 97.4 |
| 13.0 s | 131.9 | **121.9** | 128.4 |
| 16.0 s | 178.0 | **106.4** | 157.2 |
| 20.0 s | 192.3 | **152.2** | 199.6 |
| 25.1 s | 272.3 | **206.7** | 260.1 |
| 30.0 s | 283.5 | **222.6** | 304.8 |

- **Buckets beat parakeet-mlx at every length, 1.25–1.6×.** Long clips are not inherently MLX's territory.
- **Symbolic beats MLX up to ~16 s and is about even beyond.** It falls further behind the buckets as length grows.
  Hypothesis: BEAM tuned the symbolic kernels on the first call (1.5 s, ~20 encoder frames) and those choices are
  poor at 375 frames. Test: fresh cache, tune on 30 s first (below).
- The 13 s clip (14 s bucket) is slower than the 16 s one: probably BEAM variance for that bucket. To recheck.

### Why symbolic fell behind on long clips, and the fix

**Hypothesis 1, "BEAM tuned the symbolic kernels at the first length it saw (1.5 s)": wrong.** With a fresh kernel cache
(`CACHEDB=/tmp/...`) and the sweep run longest-first (tuned at 30 s), the curve was unchanged (30 s: 300 vs 305 ms;
6 s: 64 vs 62). The same run gave the clean-machine cold start: **43.6 s for the first-ever call** (capture + every
BEAM search from scratch). Every later length runs at warm speed on its first call.

**Stage split** (`scripts/bench_split.py`): symbolic was ~33% slower in features+encoder at both 6 s and 30 s, a
constant factor, not a tuning artifact. Narrowing it down at T' = 376 (30 s), fixed vs symbolic, bf16, BEAM:

| Piece (one layer) | Fixed | Symbolic |
|---|---|---|
| Attention softmax(QKᵀ)V | 1.33 ms | 1.59 ms (1.2×) |
| FFN (two 1024↔4096 matmuls) | 1.79 ms | 1.86 ms (1.04×) |
| Conv module | 1.32 ms | 1.11 ms |
| **Self-attention with relative positions** | 2.17 ms | **5.40 ms (2.5×)** |
| … `linear_pos` on the (2T−1)-row table | 0.82 ms | 3.38 ms (4.1×) |
| … `(q+v) @ pᵀ`, a (T × 2T−1) product | 0.41 ms | **5.20 ms (12.7×)** |

The culprit is the **odd length 2T − 1 = 16j − 1** of the relative-position axis. With a symbolic T, the optimiser
can't tile or vectorise an axis whose length has no known factors. Every other axis is a multiple of 8.

**The fix: remove the 2T − 1 axis algebraically.** The position term is `qv_i · W_pos · pe(i − j)`, where pe holds
sinusoids of the distance. Per head, let `u_i = qv_i · W_h` (1024 wide, pairs a = u[0::2], b = u[1::2]). Expanding
sin/cos of (i − j):

    u_i · pe(i−j) = Σ_k cos(j w_k)·(a sin(i w_k) + b cos(i w_k)) + sin(j w_k)·(b sin(i w_k) − a cos(i w_k))
                  = L_i · R_j      with R_j = [cos(j w), sin(j w)]

So the position scores are one (T × 1024) @ (1024 × T) matmul per head: no 2T − 1 table, no rel_shift, no per-call
`linear_pos`. It's exact up to rounding (encoder vs NeMo: 2.9e-6 in fp32, tokens identical). It's the same
identity that makes RoPE work, applied after the fact to Transformer-XL-style positions.

| 30 s clip | features+encoder | decode |
|---|---|---|
| buckets, rel_shift | **189 ms** | 37 ms |
| buckets, sincos matmul | 236 ms | 37 ms |
| symbolic, rel_shift | 250 ms | 52 ms |
| symbolic, sincos matmul | **199–213 ms** | 43–52 ms |

With fixed shapes the shift trick is cheaper (fewer FLOPs, and rel_shift is a free view), so each mode keeps its best
form (`PARAKEET_RELPOS` defaults to `sincos` with `PARAKEET_SYMBOLIC=1`, else `shift`). Symbolic is now within ~10%
of buckets, and slightly ahead at 6 s (35 vs 37–41 ms encoder).

**Length sweep after the fix** (same setup as above; symbolic now uses the sincos form):

| Clip | parakeet-mlx | tinygrad buckets (2 s) | tinygrad symbolic (sincos) | best vs MLX |
|---|---|---|---|---|
| 1.5 s | 39.6 ms | 25.9 | **24.2** | 1.63× |
| 2.5 s | 45.1 ms | 34.9 | **25.7** | 1.76× |
| 4.0 s | 56.0 ms | 36.4 | **35.5** | 1.58× |
| 6.0 s | 76.2 ms | **49.4** | 49.8 | 1.54× |
| 8.0 s | 91.8 ms | **63.7** | 64.5 | 1.44× |
| 10.0 s | 100.9 ms | 87.6 | **78.7** | 1.28× |
| 13.0 s | 131.9 ms | 121.9 | **103.2** | 1.28× |
| 16.0 s | 178.0 ms | **106.4** | 129.5 | 1.67× |
| 20.0 s | 192.3 ms | **152.2** | 165.0 | 1.26× |
| 25.1 s | 272.3 ms | **206.7** | 220.4 | 1.32× |
| 30.0 s | 283.5 ms | **222.6** | 259.3 | 1.27× |

Both tinygrad modes now beat parakeet-mlx at every length. Symbolic wins below ~13 s (less padding: ≤0.64 s vs up
to 2 s) and buckets win on long clips (fixed-shape kernels, ~10–15% faster per frame). Symbolic has no per-length
cold cost after its first call (16.6 s here, kernels cached; 43.6 s on a clean cache); buckets pay 2.5–3.9 s on the
first call into each bucket in every new process. For a voice agent (mostly < 10 s utterances, unpredictable
lengths), symbolic is the better default.

### Startup: from ~38 s per restart to 1.2 s

With every BEAM result cached on disk, a new process still spent ~16 s on its first call and ~14 s on its second
before reaching 46 ms (symbolic mode, the 5.4 s clip). `JITBEAM=0` changed nothing, so it wasn't search. Release
0.14 couldn't run the symbolic graph at all (an assertion in its symbolic code); in bucket mode 0.14 and master
both start in ~3 s. So the cost is specific to lowering a *symbolic* graph.

cProfile said where: `to_program` → `full_rewrite_to_sink` for just 5 programs. Those are the host-side programs of
master's new HCQ runtime (`runtime/support/hcq2.py`): the captured graph becomes a C program issuing all ~800
kernel launches (the `mtl_send` calls in the clang warnings), generated by tinygrad's UOp rewriter in Python. Kernel
binaries and BEAM results are disk-cached; this code generation is not, and it's slow when every kernel argument is
a symbolic expression.

Three fixes:
1. **Skip TinyJit's eager first call.** `TinyJit` runs the function eagerly on call 0 and captures on call 1, and
   lowering symbolic graphs eagerly costs as much as capturing. Setting `jit.cnt = 1` captures immediately. That's
   safe once every weight is realized on the device first (`Tensor.realize(*get_parameters(model))`); otherwise the
   capture would include disk→device copies. Saves ~15 s.
2. **Pickle the captured graphs.** `TinyJit` implements `__reduce__` for a captured graph. The encoder graph pickles
   to 1.28 GB (it embeds the fp16 encoder weights) and loads in 0.5 s; the decoder graph is 17.5 MB. The cache lives
   in `~/.cache/parakeet-tinygrad/<key>`, where the key hashes the tinygrad commit, device, dtypes, chunk size,
   block size, max length, BEAM setting, checkpoint and the source of `model.py`. On a hit the 2.5 GB checkpoint is
   never read; only the config and vocabulary come out of the tar.
   - The decoder's state had to move into the graph first. It used to live in model tensors that a reset assigned
     to, and after unpickling the graph has its own copies. Now a `reset` input selects the start-of-sequence state
     at the top of a chunk.
3. **Don't build the module tree on a cache hit.** At first, cache-loaded graphs ran at 60 ms instead of 46 ms.
   cProfile: `_apply_map_to_tensors`, which walks every live tensor on each realize, visited 708k nodes per call vs
   138k. The ~725 unrealized `Tensor.zeros` weight placeholders of an unloaded model were being walked every call.
   Building the modules lazily (only if weights are ever needed) fixed it: **44.6 ms**.

| Startup, 5.4 s clip, M5 | Load | First call | Then |
|---|---|---|---|
| before | 7.7 s | 16 s, then 14 s | 46 ms |
| skip eager call | 10.4 s | 17 s | 46 ms |
| **JIT cache hit** | **1.2–2.0 s** | **0.4 s** | **44.6 ms** |
| clean machine, no caches at all | ~8 s | ~45 s (captures + BEAM, then saves the cache) | 46 ms |

Validation: parity tests pass from the cache path, and 300 LibriSpeech utterances transcribed by a cache-started
process match the earlier full run on 299 (the one difference is a near-tie, "Hedge A fence" vs "HEGE A FENCE.").

**BEAM variance is real.** The same decode graph got 43–45 ms from one kernel cache's search and 52 ms from
another's, and runs vary ±5% besides. Differences under ~10% need several runs (and ideally several searches)
before they mean anything.

**Cold (first call at a new length):**
- parakeet-mlx: no penalty (one 183 ms outlier at 2.5 s).
- Symbolic: one 18 s first call ever (capture + the BEAM searches not yet cached), then every new length runs at
  warm speed on its first call.
- Buckets: 2.5–3.9 s on the first call into each new bucket (JIT capture; most BEAM results were already in the
  disk cache from earlier runs. Clean-cache numbers below).

## Provenance and licensing

- **Parakeet TDT 0.6B v2** is NVIDIA's model (released 2025-05-01; card names no individual authors), CC-BY-4.0.
  Architecture papers: Rekesh et al., Fast Conformer (arXiv:2305.05084); Xu et al., TDT (arXiv:2304.06795).
- **NeMo** is NVIDIA's toolkit (Apache-2.0) the model was trained with; the `.nemo` file is its packaging format, and
  it's the reference implementation.
- **parakeet-mlx** (senstella, Apache-2.0) is an independent MLX reimplementation following NeMo's architecture, with
  its STFT adapted from mlx-examples' Whisper, hence the front-end differences above.
- This repo is a from-scratch tinygrad reimplementation that closely mirrors NeMo's structure and logic. It is
  Apache-2.0 like NeMo, with a NOTICE crediting NeMo and parakeet-mlx; the weights are downloaded, not redistributed.

## NVIDIA over Thunderbolt on the Mac: RTX 5090 in an ADT-Link UT4G dock

tinygrad drives NVIDIA (Ampere+) and AMD GPUs on macOS over USB4/Thunderbolt with its own userspace driver, the
TinyGPU app and driver extension (`docs/tinygpu.md`). tinygrad master's NV backend lists the RTX 50-series PCI IDs
(0x2b00) and has Blackwell compute classes.

The driver isn't the hard part; the compiler is. tinygrad generates CUDA C/PTX for NVIDIA, but turning that into
SASS needs NVIDIA's `nvcc`/`ptxas`, which don't exist for macOS. The documented route (`extra/setup_nvcc_osx.sh`) builds
an Ubuntu 22.04 arm64 Docker image with CUDA 12.8's `nvcc`, and installs a `~/.local/bin/nvcc` shim. The shim
`docker exec`s into a persistent container that mounts `$HOME` and `/var/folders` and idles out after 5 minutes.
Checked on this Mac: `nvcc -arch=sm_120` compiles a test kernel to Blackwell SASS through the shim. (Alternative not
tried: Mesa's open-source NAK compiler, `pip install tinymesa`, which tinygrad's NV backend also supports.)

Setup steps:
1. TinyGPU driver extension: installed and enabled (System Settings → Login Items & Extensions).
2. `brew install --cask docker-desktop` (needs an admin password), launch it once.
3. `sh setup_nvcc_osx.sh` (no sudo), with `~/.local/bin` on `PATH`.
4. Plug in the GPU and run with `DEV=NV`.

### Getting it to run: a tinygrad regression and three snags

1. **The dock.** It didn't enumerate until it was powered on and macOS's "Allow accessory to connect?" prompt was
   accepted. Then: ADT-Link UT4G at 40 Gb/s, NVIDIA PCI device `10de:2b85` (RTX 5090).
2. **tinygrad master can't drive a Mac eGPU any more.** PR #17984 ("remove hcq1 remote for now", nimlgen,
   2026-09-05, empty description) deleted `APLRemotePCIDevice`, the class that talks to the TinyGPU app, along with
   the hcq1 remote code it subclassed. PR #18173 ("bring back remote", a week later) restored remote GPUs for hcq2,
   but not the macOS path. On master, macOS finds the GPU through IOKit and then hands it to the Linux `PCIDevice`
   (`/sys/bus/pci/...`), which fails. `docs/tinygpu.md` and `extra/setup_tinygpu_osx.sh` still reference the deleted
   class, so the official setup says "Your tinygrad is too old" on the newest tinygrad.
   **Workaround: pin the commit just before the removal** (`33cd373a`, 2026-09-05) in a separate venv. It opened the
   5090 in 6 s (`arch=sm_120`, `PCIIface` over `APLRemotePCIDevice`).
3. **That commit predates the symbolic-shape support Parakeet's default mode needs** (`val is only for consts`,
   like 0.14). So the 5090 runs with `PARAKEET_SYMBOLIC=0`, length buckets. It also opens weight files read-write;
   `PARAKEET_NEMO=<writable copy>` points the package at a local checkpoint.
4. **Its built-in compiler path is flaky.** On macOS that commit compiles through an NVRTC server in its own Docker
   image (`ghcr.io/tinygrad/cuda-arm64`), which returned an empty binary for the decoder kernel ("Buffer size too
   small (0 instead of at least 1408 bytes)"). `DEV=NV:CC` uses real `nvcc` through the `setup_nvcc_osx.sh` shim
   and works.
5. **The nvcc shim kills long searches.** Its container runs `sleep 300`: it dies 5 minutes after it *starts*, not
   after it was last used, and SIGKILLs any compile in flight (`nvcc` exit 137). That surfaced midway through a
   BEAM sweep. Fix: `sleep infinity`.

Fans: the 5090's fans spin up and down each time a process opens the GPU. tinygrad boots the GPU's firmware itself
(no NVIDIA driver on macOS), and the fans run until the firmware takes over and its zero-RPM idle curve stops them.

### Results (bucket mode, fp16, `JITBEAM=2`; parity identical to NeMo on the test clip)

| 5.4 s clip, warm | M5 GPU (default, symbolic) | RTX 5090 over Thunderbolt (buckets) |
|---|---|---|
| features + encoder | ~32 ms | 21.4 ms |
| decode (8 steps per sync) | ~10 ms | 8.8 ms (32 steps: 14.2, 64: 14.7) |
| end-to-end | 44.5 ms | 39.0 ms |

The 5090 is far from busy. The encoder does ~90 GFLOP in 21 ms (~4 TFLOP/s) on a card capable of well over 100:
~26 µs per kernel across ~800 kernels, the cost of launching each kernel over Thunderbolt through TinyGPU, not
compute. End-to-end adds ~9 ms of host work and transfers. Gains from here would need fewer, larger kernels or
batching several utterances. The one-time BEAM search over the link is slow: 140 s + 346 s for the first bucket.

**Latency vs length on the 5090** (warm, fp16, buckets, `JITBEAM=2`; 1.5–10 s and 13–30 s ran in two processes):

| Clip | parakeet-mlx (M5) | tinygrad M5 (default) | tinygrad RTX 5090 eGPU (buckets) | 5090 vs MLX |
|---|---|---|---|---|
| 1.5 s | 39.6 ms | 24.6 | 28.8 | 1.37× |
| 2.5 s | 45.1 ms | 25.4 | 29.3 | 1.54× |
| 4.0 s | 56.0 ms | 35.8 | 32.8 | 1.71× |
| 6.0 s | 76.2 ms | 49.7 | 39.8 | 1.91× |
| 8.0 s | 91.8 ms | 63.9 | 41.8 | 2.20× |
| 10.0 s | 100.9 ms | 77.5 | 52.0 | 1.94× |
| 13.0 s | 131.9 ms | 102.4 | 57.9 | 2.28× |
| 16.0 s | 178.0 ms | 127.2 | 63.1 | 2.82× |
| 20.0 s | 192.3 ms | 160.1 | 66.2 | 2.91× |
| 25.1 s | 272.3 ms | 213.5 | 82.2 | 3.31× |
| 30.0 s | 283.5 ms | 248.6 | 78.1 | 3.63× |

Below ~3 s the M5's integrated GPU wins (24.6 vs 28.8 ms at 1.5 s): per-kernel launch cost over Thunderbolt
dominates tiny workloads. The 5090 is ahead from 4 s, clearly from 6–8 s, and 3.2× the M5 at 30 s (78 vs 249 ms).
That's where the encoder's matmuls get big enough to hide the launch cost. One
process capturing many bucket graphs crashed in the old commit's NV runtime (`'NVComputeQueue' object has no
attribute 'hw_page'`, after an IndexError); each bucket works in a fresh process.

## Long-form audio: a single 10-minute pass

Test file (`data/long/chapter_10min.wav`, built from LibriSpeech test-clean): 611.7 s, 51 utterances, 1,697 words.
It's chapter 5639-40744 (8.4 min) followed by part of chapter 672-122797 (a different speaker), with 0.25 s gaps.
Scored with `scripts/long_audio.py` (same normaliser as the WER runs). Single pass, full attention, as NeMo does by
default: about 7,650 encoder frames, so attention scores are about 0.9 GB per layer in fp16. The port needed two
changes: the relative-position table grew to 10,000 encoder frames (13 min), and the run raises tinygrad's 30 s
GPU-hang timeout (`Compiled.wait_timeout_ms`), which a 10-minute graph legitimately exceeds.

| System | Time (M5) | WER | Words out |
|---|---|---|---|
| NeMo, fp32, CPU | 103.6 s | 14.79% | 1,469 |
| tinygrad Metal fp32 (shift rel-pos), default kernels | 50.5 s | 15.44% | 1,458 |
| tinygrad Metal fp16 (shift), default kernels | 35.0 s | 15.44% | 1,458 |
| tinygrad Metal fp16 (sincos), default kernels | 77.0 s | 15.44% | 1,458 |
| **tinygrad RTX 5090 over Thunderbolt**, fp16 (shift), default kernels | **10.4 s** | 15.44% | 1,458 |

At this size the 5090 is finally compute-bound rather than launch-bound: 3.4× the M5, identical transcript.

- **Both NeMo and the port drop the second chapter.** The first 8.4 min come out at 2.1% WER, then almost nothing
  after the speaker change. NeMo emits one stray sentence from much later and then stops. This is the model in a
  single long full-attention pass, not a port bug: the port's transcript is within **0.75% WER of NeMo's**.
- fp32, fp16 and both relative-position forms give identical transcripts. At this length the `shift` form is
  ~2× faster than `sincos` (with fixed shapes it does fewer FLOPs, as on short clips).
- For long recordings NeMo recommends switching to local attention (`rel_pos_local_attn`, window 128) or chunked
  inference. The practical route here would be overlapping ~30 s chunks through the fast symbolic graph, stitched
  with TDT's token timestamps (parakeet-mlx's `transcribe(chunk_duration=...)` does this). Not implemented yet.

## Final-code re-runs (2026-11-22)

- **Mac, default settings, final committed code:** LibriSpeech test-clean WER 1.63%, 2,611/2,620 identical to NeMo
  after normalisation, 0.02% WER vs NeMo's output, 2,618/2,620 transcripts identical to the earlier run
  (`results/tinygrad_metal_f16_symbolic_final.jsonl`).
- **5090, full test-clean:** one process per 2 s length bucket, default kernels (searching uncached buckets over
  Thunderbolt would take hours; WER doesn't depend on it). One process can't hold more than ~6 captured graphs:
  `alloc_sysmem` via the TinyGPU server fails with an IndexError (then `'NVComputeQueue' object has no attribute
  'hw_page'` during cleanup). That was also the cause of the earlier sweep crash.
- **5090 result:** WER 1.63%, 2,611/2,620 identical to NeMo after normalisation, 0.02% WER vs NeMo's output;
  raw-identical to the M5 fp16 bucket run on 2,591/2,620 (`results/tinygrad_nv_half_rtx5090.jsonl`).
- **CUDA baselines** (NeMo on CUDA, onnx-asr on onnxruntime-gpu, and tinygrad `DEV=CUDA` natively) need Linux; CUDA
  can't run on macOS, where the 5090 has only tinygrad's driver. Dropped: the published baseline is MLX.
  `scripts/linux_cuda_baselines.sh` remains as an optional extra.

## Variable-length mode on the eGPU's older tinygrad (33cd373a)

The RTX 5090 eGPU needs tinygrad `33cd373a`, where symbolic-length mode first didn't compile, so the 5090 used 2 s
length buckets: ten graphs, ~90 s of graph capture on every start. Two fixes made one variable-length graph work there:

1. **A backported compiler fix** (`parakeet_tinygrad/compat.py`). The old commit's range-shrinking pass
   (`codegen/simplify.py: mark_gated`) compared a loop bound with `.val`, which asserts when the bound is symbolic
   (`val is only for consts, got Ops.ADD`). Master uses `.vmax` and a `minimum` clamp. The shim swaps master's body
   into the old function, only when the old source is detected. Kernels compile in spawned worker processes, which
   import tinygrad fresh, so the pool's initializer applies the shim there too.
2. **Pre-emphasis moved to the host in symbolic mode.** Correct, but the 5090 took 4.9 s to encode 11 s of audio, and
   the time grew quadratically. One kernel was 4.84 of 4.91 s: `r_(blocks*10240+159)_(blocks*10240+159)`, a
   samples × samples reduction. It came from NeMo's length mask `arange(L) < n_samples` over the raw audio:
   tinygrad builds `arange` as a cumulative sum. With a concrete `L` it's rewritten to an index, but with a
   symbolic `L` on the old commit it stays a literal O(L²) reduction (176k × 176k for 11 s). Pre-emphasis is one
   numpy pass, and the padded input is already zero past the end, so the mask goes away.

On the 5090:

| Utterance | Symbolic, before | **Symbolic, now** | 2 s length buckets |
|---|---|---|---|
| 1.5 s | 129 ms | **45 ms** | ~30 ms |
| 4.6 s | 1,051 ms | **53 ms** | ~45 ms |
| 11 s | 5,246 ms | **70 ms** | ~80 ms |

Process start to first transcript: **6.2 s** (the captured graph loads from the pickle cache), against ~90 s of
bucket captures. Parity on Metal is unchanged (tokens and text identical).
