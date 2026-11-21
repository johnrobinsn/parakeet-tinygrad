"""Stage split (features+encoder vs decode loop) for one file, in the current mode (PARAKEET_SYMBOLIC or buckets).

  python scripts/bench_split.py path.flac|wav [runs]
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import parakeet_tinygrad.model as M  # noqa: E402  (before tinygrad)
from tinygrad import Device, Tensor, Variable, dtypes  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402


def sync(): Device[Device.DEFAULT].synchronize()


if __name__ == "__main__":
  model, vocab = M.ParakeetTDT.from_pretrained()
  audio, _ = sf.read(sys.argv[1], dtype="float32")
  cfg, n = model.cfg, len(audio)
  n_frames = n // cfg.hop_length
  n_enc = cfg.encoded_length(n_frames)
  n_enc_t = Tensor([n_enc], dtype=dtypes.int32).realize()
  n_t = Tensor([n], dtype=dtypes.int32).realize()
  if M.SYMBOLIC:
    blocks = max(1, -(-n_frames // M.SYM_BLOCK))
    buf = np.zeros(blocks * M.SYM_BLOCK * cfg.hop_length + cfg.hop_length - 1, dtype=np.float32); buf[:n] = audio
    a = Tensor(buf).realize()[:Variable("blocks", 1, model._max_blocks).bind(blocks) * (M.SYM_BLOCK * cfg.hop_length) + cfg.hop_length - 1]
    enc_fn, dec_fn = model._encode_sym, model._decode_sym
  else:
    Tb = M.bucket_frames(n_frames)
    pad = np.zeros(Tb * cfg.hop_length + cfg.hop_length - 1, dtype=np.float32); pad[:n] = audio
    a = Tensor(pad).realize()
    model.transcribe_tokens(audio)
    enc_fn, dec_fn = model._encode_jits[Tb], model._decode_jits[Tb]
  rows = []
  for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6):
    sync(); t0 = time.perf_counter(); enc_proj = enc_fn(a, n_t, n_enc_t); sync(); te = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter(); hyp = model._decode_loop(dec_fn, enc_proj, n_enc, n_enc_t); td = (time.perf_counter() - t0) * 1000
    rows.append((te, td))
  te, td = np.min(np.array(rows[2:]), axis=0)
  print(f"{'symbolic' if M.SYMBOLIC else 'buckets'} {n / 16000:.1f}s: features+encoder {te:.1f} ms  decode {td:.1f} ms ({len(hyp)} tokens, {n_enc} enc frames)")
