# Parakeet on tinygrad: NVIDIA's speech recognizer in 715 lines, faster than MLX on a Mac, and the same code on an RTX 5090

*Draft. Numbers measured 2026-11-21/22 on a base MacBook Pro M5 (32 GB) and an RTX 5090 in a Thunderbolt dock on the
same Mac. Code: [parakeet-tinygrad](https://github.com/johnrobinsn/parakeet-tinygrad).*

## TL;DR

I ported NVIDIA's [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), one of the best open
English speech recognizers, to [tinygrad](https://github.com/tinygrad/tinygrad). It reads NVIDIA's original `.nemo`
checkpoint directly (no PyTorch, no NeMo at runtime), and:

- **matches NVIDIA's reference implementation**: 1.63% WER on LibriSpeech test-clean vs 1.64% for NeMo itself, with
  2,611 of 2,620 transcripts identical after normalisation;
- **beats [parakeet-mlx](https://github.com/senstella/parakeet-mlx) on Apple Silicon at every length I tested**: 25 ms
  vs 40 ms for a 1.5 s utterance, 45 vs 71 ms for 5.4 s, 249 vs 284 ms for 30 s;
- **starts in ~1.5 s** once its compiled graphs are cached;
- **runs the same model code on an RTX 5090** plugged into the same MacBook over Thunderbolt: 78 ms for 30 s of audio,
  3.6× parakeet-mlx, and a 10-minute file in 10.4 s.

| Utterance | parakeet-mlx (M5) | tinygrad, M5 GPU | tinygrad, RTX 5090 eGPU |
|---|---|---|---|
| 1.5 s | 39.6 ms | **24.6 ms** | 28.8 ms |
| 6 s | 76.2 ms | 49.7 ms | **39.8 ms** |
| 16 s | 178.0 ms | 127.2 ms | **63.1 ms** |
| 30 s | 283.5 ms | 248.6 ms | **78.1 ms** |

It wasn't all smooth: there's a cold-start cost (with a fix), a few tinygrad bugs (with workarounds and upstream
repros), and a regression that means the eGPU currently needs an older tinygrad. All of that is below.

## Why tinygrad, when MLX already works?

This port is the first step in moving [AvatarVoice](https://www.storminthecastle.com/posts/avatar-voice/), my real-time
voice chat with a lip-synced diffusion avatar, onto tinygrad. AvatarVoice already runs on a MacBook: the avatar's
flow transformer in MLX, everything else on PyTorch's Metal backend or other runtimes. Speech recognition uses
Parakeet through parakeet-mlx. So why rewrite working code?

**A sovereign stack.** AvatarVoice today stands on PyTorch, MLX, ONNX Runtime, CTranslate2, vLLM and a Rust TTS
runtime, each with its own kernels, memory allocator and opinions. tinygrad is one framework from the tensor API down
to the GPU command queues. On macOS it even drives an NVIDIA card through its own userspace driver, with no CUDA
runtime and no NVIDIA kernel driver. (Honest caveat: it still needs NVIDIA's `nvcc` to produce machine code, which
on a Mac runs in a Docker container.) The goal is one stack I understand end to end, for every model in the app.

**The allure of tiny.** tinygrad master is about 35,000 lines of Python, excluding auto-generated hardware bindings.
Leave out its 16 hardware backends too and it's about 25,700. That's small enough to actually read. When something
broke during this port (and things did), the fix was always "open the file and look": the shape simplifier, the
strided-conv bookkeeping, the JIT, the device scan. I never had to treat the framework as a black box. The port
itself is 715 lines, including the weight loader.

**BEAM search and fusion.** tinygrad builds a lazy graph, fuses operations into kernels, and with `BEAM=2` it
searches over each kernel's tiling, unrolling and vectorisation by timing real candidates on your GPU. On this port
that took the encoder from 123 ms (default kernels) to 42 ms on the first try, with no hand-written kernels. The
search costs about a minute per graph, once; the results are cached on disk.

**Same model, many GPUs.** The model file has no Metal- or CUDA-specific code. The M5 numbers and the RTX 5090
numbers above come from the same `model.py`; switching is `DEV=NV`. And BEAM tunes the kernels separately for each
GPU.

MLX is excellent. parakeet-mlx is a clean port, and it's the speed baseline here. But MLX is Apple-only by design, and
for AvatarVoice I want one stack that can be tuned across the M5's integrated GPU, a 5090 in a dock, and a Linux box.

## The model in one paragraph

Parakeet TDT is NVIDIA's FastConformer encoder plus a Token-and-Duration Transducer decoder (papers: Rekesh et al.,
[arXiv:2305.05084](https://arxiv.org/abs/2305.05084); Xu et al., [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)).
Audio becomes a 128-bin log-mel spectrogram at 100 frames/s. An 8× convolutional subsampler feeds 24 Conformer layers
(d = 1024, 8 heads; macaron feed-forwards, Transformer-XL relative-position attention, a depthwise convolution with
BatchNorm). The decoder is RNN-T-style, but the joint network predicts both a token and *how many encoder frames to
skip* (0–4). A 2-layer LSTM tracks the emitted text. 600M parameters, CC-BY-4.0.

## Porting: match the reference, not another port

**Weights without torch.** A `.nemo` file is a plain tar holding a YAML config, a torch zip checkpoint and the
tokenizer files. `tinygrad.nn.state.tar_extract` + `torch_load` read it straight from disk. I named every module after
NeMo's, so `load_state_dict(strict=True)` takes all 725 tensors with zero renaming. The checkpoint even carries the
STFT window and mel filterbank, so no librosa either.

**The audio front-end.** parakeet-mlx's log-mel differs from NeMo's in four small ways:

| | NeMo | parakeet-mlx |
|---|---|---|
| Window | symmetric Hann | periodic Hann |
| STFT padding | zeros | reflect |
| Magnitude | √(re² + im²) | \|re\| + \|im\| |
| Log guard | log(x + 2⁻²⁴) | log(x + 1e-5) |

The model shrugs these off, but parity is the point, so I followed NeMo. tinygrad has no FFT, so the STFT is framing
(`unfold`) plus a matmul against a 512 × 514 cos/sin basis, which costs almost nothing at 257 bins.

**Parity.** A small script in a separate environment (with NeMo installed) dumps reference tensors. The tests then
compare against them without torch: log-mel within 6e-5 relative error, encoder output within 8e-7 (fp32), tokens
identical. The first end-to-end run got NeMo's transcript on the first try, including NeMo's own mistake of hearing
"tinygrad" as "Tenogrid" in my synthetic test clip.

## Making it fast

The first correct version took 604 ms for a 5.4 s clip. The path to 45 ms:

| Step | Encoder | Decode | End-to-end |
|---|---|---|---|
| eager everything | 337 ms | 250 ms | 604 ms |
| TinyJit + length buckets + on-device decoding | 240 | 25 | 266 |
| + BEAM search | 51 | 23 | 77 |
| + bf16, 8 decode steps per sync, fused decoder tables | 38 | 8 | 47 |
| final defaults (fp16, one graph for all lengths) | ~32 | ~10 | 45 |

**TinyJit** captures the ~750 kernels of the encoder once and replays them, instead of rescheduling them in Python on
every call.

**Decoding on the GPU.** Greedy TDT is a data-dependent loop: emit a token or a blank, then skip 0–4 frames, with a
cap of 10 symbols per frame. The naïve version round-tripped to Python twice per step. I moved the whole rule onto the
GPU: the frame pointer, the symbol counter, the LSTM state and the last token are tensors, updated with `where`. A
JIT'd chunk runs 8 steps per sync. Interestingly, smaller chunks were *faster*: the sync is cheap, and the real cost
is reading the decoder's weights every step. So I fused them: layer 0's input gates depend only on the token and
become a precomputed lookup table, and layer 1 does one matmul instead of two. With those tables in 16-bit floats,
decoding fell from 250 ms to 8 ms, 4× faster than parakeet-mlx's decoder.

**fp16, and an overflow.** fp16 first produced an empty transcript. Tracing per-layer magnitudes showed the residual
stream peaking around 1,900, comfortably inside fp16's 65,504. But LayerNorm squares it (3.6 million). Running only the
LayerNorms in fp32 fixed it. On LibriSpeech, fp16 then matched NeMo as closely as fp32 (both 0.02% WER against
NeMo's own output, vs 0.10% for bf16), and it's the fastest on the M5.

## One graph for every length

TinyJit wants fixed shapes, but every utterance has a different length. The first answer was length buckets: pad to
the next multiple of 2 s and mask the padding exactly as NeMo masks a batch, so the results are identical. That works,
but each bucket is its own graph, with its own ~3 s capture per process and ~1 minute of BEAM search per machine.

tinygrad supports symbolic shapes: pass `x[:, :Variable("n", 1, max).bind(n)]` and one captured graph serves every
`n`. Getting Parakeet through that hit three walls in tinygrad's shape simplifier, and each needed an exact rewrite:

1. **Strided convolutions.** The pooling helper computes `smax(1, ceildiv(o·s − d, i))`, and after one stride-2 conv
   the simplifier can't prove that equals 1. Fix: 1×1 convs as matmuls (which is what they are), and stride-2 convs as
   stride 1 in time followed by keeping every other frame.
2. **Transformer-XL's `rel_shift`.** Its reshape fails an element-count check: `k·(16k−8) == k·(2k−1)·8` can't be
   proven, though both sides are 8k(2k−1). Fix: the same shift as one flat slice.
3. **A performance cliff.** Once it ran, the symbolic encoder was 2.5× slower in attention. The relative-position axis
   has length 2T − 1, an odd number with no known factors, and the optimiser can't tile it. One matmul ran 12.7×
   slower than with concrete shapes.

The fix for the third turned out to be my favourite part of the project. The position term is
`q · W_pos · pe(i − j)`, where `pe` holds sinusoids of the distance between positions i and j. Expanding sin and cos
of a difference,

    u_i · pe(i−j) = Σ_k cos(j·w_k)·(a_k sin(i·w_k) + b_k cos(i·w_k)) + sin(j·w_k)·(b_k sin(i·w_k) − a_k cos(i·w_k))

with `u_i = q_i · W_h` (a = its even entries, b = its odd ones). So the whole term is one ordinary T × T matmul per
head: no 2T − 1 table, no shift trick. It's exact up to rounding (encoder within 3e-6 of NeMo in fp32, identical
LibriSpeech accuracy). It's the same identity that makes RoPE work, applied after the fact to Transformer-XL-style
positions. With it, and with lengths padded to multiples of 8 encoder frames (0.64 s), the single symbolic graph
runs within ~10% of fixed-shape kernels. On short clips it's even faster, because it pads less.

## Startup: from ~38 s to 1.5 s

With every BEAM result cached on disk, a fresh process still spent about 30 s before its first fast transcription.
Profiling showed tinygrad's code generation for the symbolic graph's *host-side* program (the C program that issues
all ~800 kernel launches), which isn't cached between processes. Three fixes:

- **Skip TinyJit's eager first call** (`jit.cnt = 1`), safe once all weights are already on the GPU. Saves ~15 s.
- **Pickle the captured graphs.** A captured `TinyJit` pickles: 1.3 GB including the fp16 weights, loading in 0.5 s.
  On a cache hit the 2.5 GB checkpoint is never read.
- **Don't build the model's modules on a cache hit.** At first cache-loaded graphs ran at 60 ms instead of 45. On every
  realize, tinygrad walks all live tensors, and the ~725 unrealized weight placeholders of an unloaded model were
  being walked on every call.

Result: load in 1.2–2.0 s, first transcription 0.4 s, then 45 ms.

## Accuracy

LibriSpeech test-clean, all 2,620 utterances (5.4 h), WER with the Whisper English normaliser (as the Open ASR
Leaderboard does):

| System | WER | Identical to NeMo (normalised) |
|---|---|---|
| NVIDIA model card | 1.69% | — |
| NeMo, fp32, CPU (reference run) | 1.64% | — |
| tinygrad M5, fp16, symbolic (default) | 1.63% | 2,611 / 2,620 |
| tinygrad M5, fp32 | 1.62% | 2,611 |
| tinygrad M5, bf16 | 1.62% | 2,579–2,580 |
| tinygrad RTX 5090 eGPU, fp16, buckets | 1.63% | 2,611 |

## The RTX 5090 over Thunderbolt

tinygrad's TinyGPU app plus its driver extension let it drive NVIDIA (Ampere+) and AMD GPUs over USB4/Thunderbolt on
macOS. I put an RTX 5090 in an ADT-Link UT4G dock on the same MacBook (40 Gb/s). The snags, in order:

- The dock didn't show up until it was powered on and I accepted macOS's "Allow accessory to connect?" prompt.
- **Current tinygrad master can't do it.** The macOS device class was removed in tinygrad PR #17984 ("remove hcq1
  remote for now", September) and never restored; the docs still reference it. The commit just before works. But it
  predates the symbolic-shape support, so the 5090 runs in bucket mode.
- That commit's built-in Docker compile server returned an empty binary for one kernel. Compiling with real `nvcc`
  (`DEV=NV:CC`, through tinygrad's Docker shim) worked.
- The shim's container is started with `sleep 300`, so it dies 5 minutes after *starting* and kills any compile in
  progress. That broke a long BEAM search; `sleep infinity` fixes it.
- One process can only hold about six captured graphs before host-memory allocation through TinyGPU fails, so
  long benchmark runs go one length bucket per process.
- The 5090's fans spin up and down each time a process opens it: tinygrad boots the GPU's firmware itself, and the
  firmware's zero-RPM idle curve kicks in afterwards. That's normal.

Once running, it matched NeMo on the parity tests, and on all of LibriSpeech test-clean (1.63% WER, 2,611/2,620
identical to NeMo). Its transcripts are raw-identical to the M5's fp16 run on 2,591 of 2,620 utterances: different
GPU, compiler and tinygrad version, same answers. The latency table at the top tells the story. Below ~3 s the M5's
integrated GPU wins, because launching each of ~800 kernels over Thunderbolt costs ~26 µs and dominates tiny
workloads: the encoder runs at ~4 TFLOP/s on a card capable of far more. From 4 s the 5090 is ahead, and at 30 s it
does 78 ms (3.2× the M5). On a 10-minute file it takes 10.4 s against 35 s on the M5, with an identical transcript.

## What about CUDA?

On the Mac, the fair comparison is MLX, which is Apple's own framework, on the same GPU. On NVIDIA it's the native
CUDA stack: NeMo (PyTorch) on CUDA, and ONNX Runtime GPU (what AvatarVoice uses on Linux). But CUDA doesn't run on
macOS. The 5090 here has no NVIDIA driver, just tinygrad's, so those baselines need a Linux machine. The repo ships
`scripts/linux_cuda_baselines.sh`, which runs the same three tests (WER, length sweep, 10-minute file) for tinygrad
on CUDA, NeMo on CUDA and onnx-asr on ONNX Runtime GPU. *[Results pending: to be run on an RTX PRO 6000 Linux box.]*
On Linux tinygrad also gets symbolic shapes and the graph cache, and loses the Thunderbolt hop, which should help the
short-utterance numbers most.

## Long audio: a caveat about the model

I also ran a 10-minute file (two LibriSpeech chapters, two speakers) in a single pass. Both NeMo and the port drop
the second chapter: the first 8.4 minutes come out at 2.1% WER, then almost nothing. That's Parakeet's behaviour
in one long full-attention pass, not the port's. The port's transcript is within 0.75% WER of NeMo's, and fp32, fp16,
both position-term forms and the 5090 all give identical output. For long recordings NeMo recommends local attention
or chunked inference; overlapping ~30 s chunks through the fast graph is the obvious next step.

## What I'd tell the tinygrad folks

All reproduced on master as of 2026-11-22, with minimal repros in the repo's `upstream/` folder:

- the macOS eGPU regression above, and the 5-minute `nvcc` shim timeout;
- `HCQ_RUNTIME_DEV` defaults to `CPU:LLVM` on macOS, so the first compile fails without an LLVM install
  (`CPU:CLANG` works);
- the two symbolic-shape simplifier gaps, and the odd-length-axis performance cliff;
- a TinyJit input that is a contiguous slice of another buffer is rejected;
- capture codegen for symbolic graphs isn't cached across processes (pickling the TinyJit is a great workaround).

## Honest limits

- Warm numbers assume a warmed-up process. The first-ever run on a machine spends ~45 s capturing and searching.
- The eGPU path needs an older tinygrad and length buckets, and it has no graph cache yet.
- Single-pass long audio inherits the model's limits; chunking isn't implemented.
- I measured one Mac and one NVIDIA card; your mileage will vary with BEAM's search, which itself varies by up to ~15–20%
  between searches.

## What's next

Parakeet is the first of AvatarVoice's models to move. Next is the avatar's flow transformer (RoPE, a KV ring buffer,
the whole diffusion step in one graph), then the motion decoder (grid_sample and modulated convs at 512²), the TTS
and the rest. The end goal is **TinyAvatar**: the whole voice-chat avatar on one stack.

## Credits

Parakeet TDT 0.6B v2 is NVIDIA's (CC-BY-4.0). The port follows [NVIDIA NeMo](https://github.com/NVIDIA/NeMo)
(Apache-2.0) and is tested against it. [parakeet-mlx](https://github.com/senstella/parakeet-mlx) by senstella informed
the module layout and is the speed baseline. LibriSpeech (Panayotov et al., CC BY 4.0) for evaluation.
[tinygrad](https://github.com/tinygrad/tinygrad) by tiny corp. The code is Apache-2.0.
