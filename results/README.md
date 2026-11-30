# Results

Raw outputs behind the numbers in [../BLOG_NOTES.md](../BLOG_NOTES.md). Machine: MacBook Pro, Apple M5 (base), 32 GB, and an RTX 5090
in a Thunderbolt dock on the same Mac (files marked `nv` / `rtx5090`).

- `<system>.jsonl`: one line per LibriSpeech test-clean utterance: `id`, `ref` (reference transcript), `hyp`,
  `seconds`, `ms`. Written by `scripts/eval_librispeech.py`; WER is computed with the Whisper English normaliser.
  - `nemo_cpu_float32`: NVIDIA NeMo, the reference implementation.
  - `tinygrad_metal_<dtype>`: this port, length-bucket mode. `_symbolic`: one graph for all lengths (the default).
  - `tinygrad_metal_f16_symbolic_final`: the default settings re-run on the final committed code.
  - `tinygrad_nv_half_rtx5090`: the RTX 5090 over Thunderbolt (tinygrad `33cd373a`, `DEV=NV:CC`), fp16, length
    buckets, default kernels.
- `lengths_<system>.json`: latency vs utterance length (`scripts/bench_lengths.py`), cold = first call at that length,
  warm = best of 5. `_beam2` = `JITBEAM=2`; `_longfirst` = lengths run longest-first on a fresh kernel cache.
  `lengths_rtx5090_tinygrad_buckets_half_beam2_part{1,2}`: the RTX 5090, fp16 buckets, in two processes (1.5–10 s,
  13–30 s; one process can't hold all the bucket graphs). parakeet-mlx (`lengths_mlx_bf16`) runs in bf16, the
  precision of its Hugging Face checkpoint.
- `long_<system>_chapter_10min.txt`: the single-pass transcript of the 10-minute file (`scripts/long_audio.py`).
  Metal fp32 and fp16 are byte-identical; the 5090's differs in two punctuation marks and is identical after
  normalisation.

The `ref` fields are LibriSpeech transcripts: LibriSpeech ASR corpus, Panayotov et al. 2015,
https://www.openslr.org/12, licensed CC BY 4.0.
