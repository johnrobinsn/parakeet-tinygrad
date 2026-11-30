"""Compare the tinygrad port against NeMo reference fixtures (see scripts/make_fixtures.py).

  python tests/test_parity.py            # default device
  DEV=CPU python tests/test_parity.py    # strict fp32 check on the CPU
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parakeet_tinygrad.model import ParakeetTDT, detokenize  # noqa: E402  (before tinygrad: sets HCQ_RUNTIME_DEV)
from tinygrad import Device, Tensor  # noqa: E402

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures"


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
  return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def main() -> int:
  model, vocab = ParakeetTDT.from_pretrained()
  fixtures = sorted(FIXTURES.glob("*.npz"))
  assert fixtures, "no fixtures: run scripts/make_fixtures.py in the reference env first"
  failed = 0
  for f in fixtures:
    ref = np.load(f)
    audio = Tensor(ref["audio"])
    mel = model.features(audio).numpy()
    enc = model.encoder(Tensor(ref["mel"])).numpy()  # encoder alone, from NeMo's mel
    tokens = [k for k, _, _ in model.decode(model.encode(audio))]  # eager, unpadded, step-at-a-time
    jit_tokens = [k for k, _, _ in model.transcribe_tokens(ref["audio"])]  # the production path: JIT'd, padded + masked (symbolic graph by default, buckets with PARAKEET_SYMBOLIC=0)
    checks = {
      "mel shape": mel.shape == ref["mel"].shape,
      f"mel rel err {rel_err(mel, ref['mel']):.2e}": rel_err(mel, ref["mel"]) < 1e-3,
      f"enc rel err {rel_err(enc, ref['enc']):.2e}": rel_err(enc, ref["enc"]) < 1e-2,
      "tokens identical": tokens == ref["tokens"].tolist(),
      "text identical": detokenize(tokens, vocab) == str(ref["text"]),
      "JIT'd tokens identical": jit_tokens == ref["tokens"].tolist(),
    }
    for name, ok in checks.items():
      print(f"[{Device.DEFAULT}] {f.stem}: {'PASS' if ok else 'FAIL'} {name}")
      failed += not ok
  return failed


if __name__ == "__main__":
  sys.exit(1 if main() else 0)
