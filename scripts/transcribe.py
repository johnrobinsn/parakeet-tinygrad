"""Transcribe a 16 kHz mono WAV: python scripts/transcribe.py file.wav [runs]"""
import pathlib, sys, time, wave

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parakeet_tinygrad.model import ParakeetTDT  # noqa: E402  (before tinygrad: sets HCQ_RUNTIME_DEV)
from tinygrad import Device  # noqa: E402


def load_wav(path: str) -> np.ndarray:
  with wave.open(path) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono 16-bit"
    return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


if __name__ == "__main__":
  t0 = time.perf_counter()
  model, vocab = ParakeetTDT.from_pretrained()
  print(f"loaded in {time.perf_counter() - t0:.1f}s on {Device.DEFAULT}")
  audio = load_wav(sys.argv[1])
  for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 1):
    t0 = time.perf_counter()
    text = model.transcribe(audio, vocab)
    dt = time.perf_counter() - t0
    print(f"[{i}] {dt*1000:.0f} ms for {len(audio)/16000:.2f}s audio (RTF {dt/(len(audio)/16000):.3f}): {text!r}")
