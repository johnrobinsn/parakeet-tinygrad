"""Build a long test file from LibriSpeech test-clean: python scripts/make_long_audio.py [seconds=610]

Concatenates the utterances of the longest chapters, in order, with 0.25 s gaps, until the target length is reached.
Writes data/long/chapter_10min.wav (16 kHz, 16-bit) and the matching reference text (.txt).
"""
import pathlib
import sys

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[1]

if __name__ == "__main__":
  target = float(sys.argv[1]) if len(sys.argv) > 1 else 610.0
  root = ROOT / "data/LibriSpeech/test-clean"
  chapter_len = lambda t: sum(sf.info(t.parent / f"{line.split()[0]}.flac").duration for line in t.read_text().splitlines())
  chapters = sorted(root.rglob("*.trans.txt"), key=chapter_len, reverse=True)
  audio, text, used = [], [], []
  for trans in chapters:
    used.append(f"{trans.parent.parent.name}-{trans.parent.name}")
    for line in trans.read_text().splitlines():
      uid, words = line.split(" ", 1)
      a, _ = sf.read(trans.parent / f"{uid}.flac", dtype="float32")
      audio += [a, np.zeros(4000, np.float32)]
      text.append(words)
      if sum(len(x) for x in audio) >= target * 16000: break
    if sum(len(x) for x in audio) >= target * 16000: break
  out = ROOT / "data/long"; out.mkdir(parents=True, exist_ok=True)
  wav = np.concatenate(audio)
  sf.write(out / "chapter_10min.wav", wav, 16000, subtype="PCM_16")
  (out / "chapter_10min.txt").write_text(" ".join(text))
  print(f"wrote {len(wav) / 16000:.1f} s, {len(text)} utterances, {len(' '.join(text).split())} words, chapters {used}")
