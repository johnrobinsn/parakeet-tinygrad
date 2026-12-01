# parakeet-tinygrad

![Parakeet on tinygrad](assets/parakeet-tinygrad.jpg)

NVIDIA's [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) speech recognizer, in
[tinygrad](https://github.com/tinygrad/tinygrad). One model file, no PyTorch, no NeMo: the original `.nemo`
checkpoint is read directly.

- **Matches NeMo.** LibriSpeech test-clean WER 1.63% (fp16) vs 1.64% for NeMo itself (fp32, CPU). After
  normalisation, 2,611 of 2,620 transcripts are identical to NeMo's.
- **Faster than [parakeet-mlx](https://github.com/senstella/parakeet-mlx) on Apple Silicon at every length tested
  (1.5–30 s).** With the defaults (fp16) on a base M5, against parakeet-mlx in bf16 (its checkpoint's precision): 1.4–1.8× for utterances under 10 s (45 vs 71 ms for a 5.4 s clip,
  25 vs 40 ms for 1.5 s), 1.1–1.4× for 10–30 s. `PARAKEET_SYMBOLIC=0` is 1.3× at 30 s.
- **Starts in ~1.5 s** once its captured graphs are cached (see below).
- **Also runs on an NVIDIA RTX 5090 in a Thunderbolt eGPU dock on the same Mac:** 29 ms (1.5 s) to 78 ms (30 s),
  3.6× parakeet-mlx at 30 s (length buckets). Needs an older tinygrad commit for now; see below.
- Runs wherever tinygrad does (Metal, CUDA/NV, CPU…).

The write-up, covering how it was built and measured: **[Parakeet on tinygrad](https://www.storminthecastle.com/posts/parakeet-tinygrad/)**
(blog post). The raw measurements behind these numbers are in [results/](results/).

## Use

```bash
uv sync                                                 # add `--extra eval` for the benchmarks and WER scripts
JITBEAM=2 uv run python scripts/warmup.py                        # once per machine: kernel search + graph capture (~45 s on an M5)
JITBEAM=2 uv run python scripts/transcribe.py samples/hello.wav   # 16 kHz mono 16-bit WAV
```

```python
import parakeet_tinygrad  # import before tinygrad (sets a macOS default, see below)
from parakeet_tinygrad.model import ParakeetTDT

model, vocab = ParakeetTDT.from_pretrained()   # downloads the .nemo from Hugging Face on first use
text = model.transcribe(audio_f32_16k, vocab)
```

Run with `JITBEAM=2` (tinygrad's kernel search). Results are cached on disk, so it's slow once. Without it,
tinygrad's default kernels are correct but several times slower. Use the same `JITBEAM` value every time: it is part of
the graph cache's key, so a run without it misses the searched graphs and captures (and caches) slow ones.

### Startup and the graph cache

The default mode compiles **one** graph for every utterance length: the time axis is a symbolic
`Variable`, padded to blocks of 0.64 s. The first transcription in a process captures that graph, which takes
~15 s of code generation. The captured graphs are then pickled to `~/.cache/parakeet-tinygrad/` (~1.3 GB; they embed
the fp16 weights). Later processes load them in ~1.5 s, skip the checkpoint entirely, and transcribe immediately.
The cache key covers the tinygrad version, device, settings and `model.py`, so changing any of them re-captures.

| Variable | Default | Meaning |
|---|---|---|
| `PARAKEET_DTYPE` | `half` | Encoder precision: `half`, `bfloat16`, `float32` (LayerNorms always fp32) |
| `PARAKEET_DECODER_DTYPE` | `half` | Prediction/joint weight tables: `half`, `bfloat16`, `float32` |
| `PARAKEET_SYMBOLIC` | `1` | One graph for all lengths. `0`: fixed 2 s length buckets (one graph each, ~10% faster on long clips) |
| `PARAKEET_MAX_SECONDS` | `30` | Longest utterance for the symbolic graph; longer audio falls back to buckets |
| `PARAKEET_JIT_CACHE` | `~/.cache/parakeet-tinygrad` | Where captured graphs are pickled; empty string disables |
| `PARAKEET_CHUNK` | `8` | Greedy decode steps per GPU round-trip |
| `PARAKEET_BUCKET_FRAMES` | `200` | Bucket size in 10 ms frames (bucket mode) |
| `PARAKEET_NEMO` | — | Path to a local `.nemo` checkpoint instead of the Hugging Face download |
| `PARAKEET_RELPOS` | `sincos` / `shift` | Relative-position attention form; default depends on the mode: `sincos` for symbolic (one plain matmul), `shift` for buckets (Transformer-XL's shift) |
| `JITBEAM` | — | tinygrad kernel search for JIT'd graphs (`2` recommended) |

### NVIDIA eGPU on macOS

tinygrad drives NVIDIA GPUs over Thunderbolt with its TinyGPU driver ([docs](https://github.com/tinygrad/tinygrad/blob/master/docs/tinygpu.md)),
and `nvcc` runs in Docker via `extra/setup_nvcc_osx.sh`. Current tinygrad master can't do this: the macOS device class
was removed in tinygrad PR #17984. So it runs on the commit just before that. That commit opens the checkpoint
read-write (point `PARAKEET_NEMO` at a writable copy), and its compiler couldn't handle the symbolic graph;
`parakeet_tinygrad/compat.py` backports master's fix when it detects the old code, so the default mode and the graph
cache work there too (first transcript ~6 s after start once cached).

```bash
uv venv ~/.venvs/tinygrad-egpu && uv pip install --python ~/.venvs/tinygrad-egpu/bin/python \
  "tinygrad @ git+https://github.com/tinygrad/tinygrad.git@33cd373ad35371ccb483c9645d0c0637a04debc2" numpy pyyaml huggingface-hub soundfile
DEV=NV:CC PARAKEET_NEMO=/path/to/writable/parakeet-tdt-0.6b-v2.nemo JITBEAM=2 \
  ~/.venvs/tinygrad-egpu/bin/python scripts/transcribe.py samples/hello.wav
```

Don't put the venv in `/tmp`: macOS deletes files there that haven't been read for a few days, which breaks it.

`DEV=NV:CC` compiles with real `nvcc`. Also change `sleep 300` to `sleep infinity` in `~/.local/bin/nvccshim`:
otherwise its container dies 5 minutes after starting and kills compiles mid-search.

### Optional: CUDA baselines (Linux + NVIDIA)

`bash scripts/linux_cuda_baselines.sh` runs the same tests (WER, latency vs length, the 10-minute file) for this port
on tinygrad `DEV=CUDA`, NeMo on CUDA, and onnx-asr on onnxruntime-gpu. (Optional; not part of the published comparison, which is against MLX.)

## How it works

- `parakeet_tinygrad/weights.py`: `.nemo` (a tar) → config, state dict and vocabulary via `tinygrad.nn.state`.
- `parakeet_tinygrad/model.py`:
  - NeMo's log-mel front-end (DFT-as-matmul);
  - the FastConformer encoder, with the relative-position attention rewritten as a plain matmul (exact: the sin/cos of a difference expands into a T × T matmul per head);
  - greedy TDT decoding as an on-device loop, synced once per 8 steps;
  - padding masked exactly as NeMo masks a batch.
- `parakeet_tinygrad/compat.py`: backports one tinygrad compiler fix to the older commit the macOS eGPU needs (a no-op
  on master).
- `tests/test_parity.py`: tinygrad vs NeMo reference tensors (`scripts/make_fixtures.py` builds them in a separate env
  with `nemo_toolkit[asr]`).
- `scripts/eval_librispeech.py`: WER on LibriSpeech test-clean, for this port or for NeMo.
- `scripts/bench.py`, `bench_split.py`, `bench_lengths.py`, `bench_mlx.py`: timing, stage split, latency vs length,
  and the parakeet-mlx baseline.
- `scripts/make_long_audio.py`, `long_audio.py`: a 10-minute LibriSpeech file and a single-pass long-audio test
  (Parakeet itself drops the second chapter in one 10-minute pass, in NeMo too: use local attention or ~30 s chunks for
  long audio).
- `upstream/`: minimal repros of tinygrad issues hit along the way.

macOS note: tinygrad master compiles small host-side helpers with LLVM by default; the package switches that to the
system clang (`HCQ_RUNTIME_DEV=CPU:CLANG`) on import, so no LLVM install is needed.

## Acknowledgements

- **Model:** [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) by NVIDIA (CC-BY-4.0). The weights
  are downloaded from Hugging Face at first use and not redistributed here.
- **Reference implementation:** [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) (Apache-2.0). The architecture, module and
  parameter names, audio preprocessing and greedy TDT decoding rule follow NeMo, and parity is tested against it.
- [parakeet-mlx](https://github.com/senstella/parakeet-mlx) (Apache-2.0) informed the module layout and is the speed
  baseline.
- Papers: Rekesh et al., *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition*
  ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Xu et al., *Efficient Sequence Transduction by Jointly
  Predicting Tokens and Durations* ([arXiv:2304.06795](https://arxiv.org/abs/2304.06795)).

## License

Apache License 2.0, the same as NeMo; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model weights are CC-BY-4.0
(NVIDIA).
