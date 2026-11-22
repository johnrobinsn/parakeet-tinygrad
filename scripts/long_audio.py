"""Transcribe one long file in a single pass and score it: python scripts/long_audio.py tinygrad|nemo data/long/x.wav

The reference text is the .txt next to the .wav. Writes results/long_<backend>_<file>.txt and prints WER and time.
"""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
  backend, wav = sys.argv[1], pathlib.Path(sys.argv[2])
  import soundfile as sf
  from scripts.eval_librispeech import wer
  audio, _ = sf.read(wav, dtype="float32")
  ref = wav.with_suffix(".txt").read_text()
  if backend == "tinygrad":
    from parakeet_tinygrad.model import ParakeetTDT
    from tinygrad import Device
    from tinygrad.device import Compiled
    Compiled.wait_timeout_ms = 30 * 60 * 1000  # tinygrad's 30 s GPU-hang timeout is too short for a 10-minute graph
    model, vocab = ParakeetTDT.from_pretrained()
    tag = f"tinygrad_{Device.DEFAULT.split(':')[0].lower()}_{model.dtype.name}"
    run = lambda: model.transcribe(audio, vocab)
  else:
    import torch
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ASRModel.restore_from(hf_hub_download("nvidia/parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo"), map_location=device).eval()
    tag = f"nemo_{device}_float32"
    def run():
      with torch.inference_mode(): return model.transcribe([audio], batch_size=1, verbose=False)[0].text
  runs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
  for i in range(runs):
    t0 = time.perf_counter(); hyp = run(); dt = time.perf_counter() - t0
    print(f"{tag} run {i}: {len(audio) / 16000:.0f} s audio in {dt:.2f} s (RTF {dt / (len(audio) / 16000):.4f}), "
          f"WER {wer([(ref, hyp)]) * 100:.2f}%, {len(hyp.split())} words", flush=True)
  (ROOT / "results" / f"long_{tag}_{wav.stem}.txt").write_text(hyp)
