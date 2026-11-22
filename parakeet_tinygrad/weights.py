"""Load Parakeet weights and config straight from a NeMo `.nemo` archive (a plain tar), no torch needed."""
from __future__ import annotations

import os
import pathlib
import tarfile

import yaml
from tinygrad import Tensor
from tinygrad.nn.state import tar_extract, torch_load

REPO_ID = "nvidia/parakeet-tdt-0.6b-v2"
NEMO_FILE = "parakeet-tdt-0.6b-v2.nemo"


def download(repo_id: str = REPO_ID, filename: str = NEMO_FILE) -> pathlib.Path:
  """The .nemo checkpoint: $PARAKEET_NEMO if set, else downloaded from (or found in) the Hugging Face cache."""
  if local := os.environ.get("PARAKEET_NEMO"): return pathlib.Path(local).expanduser()
  from huggingface_hub import hf_hub_download
  return pathlib.Path(hf_hub_download(repo_id, filename))


def _member(files: dict[str, Tensor], suffix: str) -> Tensor:
  matches = [v for k, v in files.items() if k.endswith(suffix)]
  if len(matches) != 1: raise KeyError(f"expected one member ending in {suffix!r}, found {len(matches)}")
  return matches[0]


def load_nemo(path: str | pathlib.Path) -> tuple[dict, dict[str, Tensor], list[str]]:
  """Returns (config, state_dict, vocabulary). Tensors are lazy views into the file until realized."""
  files = tar_extract(Tensor(pathlib.Path(path)))
  config = yaml.safe_load(_member(files, "model_config.yaml").data().tobytes())
  state_dict = torch_load(_member(files, "model_weights.ckpt"))
  vocab = [line.split("\t")[0] for line in _member(files, "_tokenizer.vocab").data().tobytes().decode().splitlines()]
  return config, state_dict, vocab


def load_nemo_meta(path: str | pathlib.Path) -> tuple[dict, list[str]]:
  """(config, vocabulary) only: reads two small tar members, not the 2.5 GB checkpoint."""
  with tarfile.open(path) as tar:
    names = {m.name: m for m in tar.getmembers()}
    read = lambda suffix: tar.extractfile(next(m for n, m in names.items() if n.endswith(suffix))).read()
    config = yaml.safe_load(read("model_config.yaml"))
    vocab = [line.split("\t")[0] for line in read("_tokenizer.vocab").decode().splitlines()]
  return config, vocab
