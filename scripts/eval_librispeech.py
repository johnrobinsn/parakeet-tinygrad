"""Word error rate on LibriSpeech test-clean, for this port or for NeMo (the reference).

  python scripts/eval_librispeech.py tinygrad [data/LibriSpeech/test-clean] [--limit N]
  .venv-ref/bin/python scripts/eval_librispeech.py nemo [...]

Writes results/<backend>[_<dtype>].jsonl (id, ref, hyp, seconds, ms) and prints WER with the Whisper English
normalizer (as the Open ASR Leaderboard does), plus total audio time and realtime factor.
"""
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def utterances(root: pathlib.Path):
  for trans in sorted(root.rglob("*.trans.txt")):
    for line in trans.read_text().splitlines():
      uid, text = line.split(" ", 1)
      yield uid, trans.parent / f"{uid}.flac", text


def wer(pairs: list[tuple[str, str]]) -> float:
  import jiwer
  from whisper_normalizer.english import EnglishTextNormalizer
  norm = EnglishTextNormalizer()
  refs, hyps = zip(*[(norm(r), norm(h)) for r, h in pairs], strict=True)
  keep = [i for i, r in enumerate(refs) if r.strip()]
  return jiwer.wer([refs[i] for i in keep], [hyps[i] for i in keep])


def main():
  args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in ("--limit", "--tag", "--seconds")]
  backend, root = args[0], pathlib.Path(args[1] if len(args) > 1 else ROOT / "data/LibriSpeech/test-clean")
  limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
  # --seconds LO:HI only processes utterances with LO <= duration < HI (e.g. one length bucket per process)
  dur_range = tuple(float(x) for x in sys.argv[sys.argv.index("--seconds") + 1].split(":")) if "--seconds" in sys.argv else None
  import soundfile as sf

  if backend == "tinygrad":
    from parakeet_tinygrad.model import SYMBOLIC, ParakeetTDT
    from tinygrad import Device
    model, vocab = ParakeetTDT.from_pretrained()
    tag = f"tinygrad_{Device.DEFAULT.split(':')[0].lower()}_{model.dtype.name}" + ("_symbolic" if SYMBOLIC else "")
    run = lambda audio: model.transcribe(audio, vocab)
  elif backend == "nemo":
    import torch
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel
    device = "cuda" if torch.cuda.is_available() and os.environ.get("NEMO_DEVICE", "cuda") == "cuda" else "cpu"
    model = ASRModel.restore_from(hf_hub_download("nvidia/parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo"), map_location=device).eval()
    tag = f"nemo_{device}_float32"
    def run(audio):
      with torch.inference_mode(): return model.transcribe([audio], batch_size=1, verbose=False)[0].text
  elif backend == "onnx":  # onnx-asr + onnxruntime(-gpu): AvatarVoice's Linux STT path
    import onnx_asr
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2")
    import onnxruntime as ort
    tag = "onnxasr_" + ("cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu")
    run = lambda audio: model.recognize(audio, sample_rate=16000)
  else: raise SystemExit(f"unknown backend {backend}")

  if "--tag" in sys.argv: tag += "_" + sys.argv[sys.argv.index("--tag") + 1]
  out = ROOT / "results" / f"{tag}.jsonl"; out.parent.mkdir(exist_ok=True)
  done = {json.loads(l)["id"]: json.loads(l) for l in out.read_text().splitlines()} if out.exists() else {}
  with out.open("a") as f:
    for i, (uid, path, ref) in enumerate(utterances(root)):
      if limit is not None and i >= limit: break
      if uid in done: continue
      if dur_range and not (dur_range[0] <= sf.info(path).duration < dur_range[1]): continue
      audio, sr = sf.read(path, dtype="float32"); assert sr == 16000
      t0 = time.perf_counter(); hyp = run(audio); ms = (time.perf_counter() - t0) * 1000
      done[uid] = rec = {"id": uid, "ref": ref, "hyp": hyp, "seconds": len(audio) / 16000, "ms": ms}
      f.write(json.dumps(rec) + "\n"); f.flush()
      if len(done) % 100 == 0: print(f"{len(done)} utterances, running WER {wer([(r['ref'], r['hyp']) for r in done.values()]) * 100:.2f}%", flush=True)
  recs = list(done.values())[:limit] if limit else list(done.values())
  secs, ms = sum(r["seconds"] for r in recs), sum(r["ms"] for r in recs)
  print(f"{tag}: {len(recs)} utterances, {secs / 3600:.2f} h audio, WER {wer([(r['ref'], r['hyp']) for r in recs]) * 100:.2f}%, "
        f"RTF {ms / 1000 / secs:.4f} (includes first-call JIT/BEAM)")


if __name__ == "__main__":
  main()
