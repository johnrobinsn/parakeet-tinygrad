"""End-to-end latency of `transcribe_tokens` on one file: python scripts/bench.py samples/hello.wav [runs]

Works in either mode (PARAKEET_SYMBOLIC=1 default, or 0 for buckets). Use JITBEAM=2 for searched kernels (cached after
the first run). For a features+encoder / decode split, see scripts/bench_split.py.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parakeet_tinygrad.model import SYMBOLIC, ParakeetTDT, detokenize  # noqa: E402  (before tinygrad)
from tinygrad import Device  # noqa: E402

import soundfile as sf  # noqa: E402

if __name__ == "__main__":
  t0 = time.perf_counter()
  model, vocab = ParakeetTDT.from_pretrained()
  print(f"model loaded in {time.perf_counter() - t0:.1f} s ({Device.DEFAULT}, encoder {model.dtype.name}, "
        f"{'symbolic' if SYMBOLIC else 'buckets'})")
  audio, _ = sf.read(sys.argv[1], dtype="float32")
  secs, times = len(audio) / 16000, []
  for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 10):
    Device[Device.DEFAULT].synchronize(); t0 = time.perf_counter()
    hyp = model.transcribe_tokens(audio)
    Device[Device.DEFAULT].synchronize(); times.append((time.perf_counter() - t0) * 1000)
    print(f"[{i}] {times[-1]:8.1f} ms  RTF {times[-1] / 1000 / secs:.4f}", flush=True)
  print(f"{Device.DEFAULT} best: end-to-end {min(times):.1f} ms for {secs:.2f}s audio  "
        f"text={detokenize([k for k, _, _ in hyp], vocab)!r}")
