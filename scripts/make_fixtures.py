"""Dump NeMo reference tensors for parity tests. Runs in the reference env (.venv-ref, has nemo_toolkit + torch):

  .venv-ref/bin/python scripts/make_fixtures.py samples/hello.wav [more.wav ...]

Writes fixtures/<name>.npz with: audio, mel (1, T, 128), enc (1, T', 1024), tokens, text.
Everything runs in float32 on the CPU so the reference is as exact as possible.
"""
import pathlib
import sys
import wave

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from nemo.collections.asr.models import ASRModel


def load_wav(path: str) -> np.ndarray:
  with wave.open(path) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
    return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


@torch.inference_mode()
def main(paths: list[str]):
  model = ASRModel.restore_from(hf_hub_download("nvidia/parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo"), map_location="cpu")
  model.eval()
  out_dir = pathlib.Path("fixtures"); out_dir.mkdir(exist_ok=True)
  for path in paths:
    audio = load_wav(path)
    x, n = torch.from_numpy(audio)[None], torch.tensor([len(audio)])
    mel, mel_len = model.preprocessor(input_signal=x, length=n)          # (1, 128, T+1), last frame masked
    enc, enc_len = model.encoder(audio_signal=mel, length=mel_len)        # (1, 1024, T')
    hyp = model.transcribe([audio], batch_size=1, verbose=False)[0]
    mel_np = mel[0, :, : int(mel_len)].T[None].numpy()
    enc_np = enc[0, :, : int(enc_len)].T[None].numpy()
    name = pathlib.Path(path).stem
    np.savez(out_dir / f"{name}.npz", audio=audio, mel=mel_np, enc=enc_np,
             tokens=np.array(hyp.y_sequence, dtype=np.int64), text=np.array(hyp.text))
    print(f"{name}: mel {mel_np.shape} enc {enc_np.shape} tokens {len(hyp.y_sequence)} text={hyp.text!r}")


if __name__ == "__main__":
  main(sys.argv[1:])
