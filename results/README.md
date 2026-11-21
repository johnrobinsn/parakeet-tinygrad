# Results

Raw outputs behind the numbers in [../BLOG_NOTES.md](../BLOG_NOTES.md). Machine: MacBook Pro, Apple M5 (base), 32 GB.

- `<system>.jsonl`: one line per LibriSpeech test-clean utterance: `id`, `ref` (reference transcript), `hyp`,
  `seconds`, `ms`. Written by `scripts/eval_librispeech.py`; WER is computed with the Whisper English normaliser.
  - `nemo_cpu_float32`: NVIDIA NeMo, the reference implementation.
  - `tinygrad_metal_<dtype>`: this port, length-bucket mode. `_symbolic`: one graph for all lengths (the default).
- `lengths_<system>.json`: latency vs utterance length (`scripts/bench_lengths.py`), cold = first call at that length,
  warm = best of 5. `_beam2` = `JITBEAM=2`; `_longfirst` = lengths run longest-first on a fresh kernel cache.

The `ref` fields are LibriSpeech transcripts: LibriSpeech ASR corpus, Panayotov et al. 2015,
https://www.openslr.org/12, licensed CC BY 4.0.
