"""Parakeet TDT (FastConformer encoder + Token-and-Duration Transducer decoder) in tinygrad.

Module and parameter names follow NeMo's checkpoint 1:1, so `load_state_dict` takes the `.nemo` weights directly.

Inference runs as two TinyJit'd graphs:
  * `_encode`: padded audio -> log-mel -> encoder -> joint encoder projection. Valid lengths are runtime tensors and
    padding is masked exactly as NeMo masks a padded batch.
  * `_decode_chunk`: CHUNK greedy TDT steps with all control flow (frame pointer, symbol counter, state updates)
    on the device, so the host syncs once per chunk instead of twice per step.

By default (PARAKEET_SYMBOLIC=1) one pair of graphs serves every length up to MAX_SECONDS: the time axis is a symbolic
Variable counted in SYM_BLOCK-frame blocks, and the captured graphs are pickled to disk (see the JIT cache below).
With PARAKEET_SYMBOLIC=0 (or for longer audio) each 2 s length bucket gets its own pair.
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import numpy as np
from tinygrad import Tensor, TinyJit, Variable, dtypes, nn
from tinygrad.helpers import getenv
from tinygrad.nn.state import get_parameters, get_state_dict, load_state_dict

CHUNK = getenv("PARAKEET_CHUNK", 8)  # decoder steps per JIT call (8 is fastest on an M5)
BUCKET_FRAMES = getenv("PARAKEET_BUCKET_FRAMES", 200)  # length buckets: multiples of 2 s (200 mel frames)
SYMBOLIC = getenv("PARAKEET_SYMBOLIC", 1)  # one JIT for every length (variable time axis) instead of length buckets
SYM_BLOCK = 64                              # symbolic mode: lengths are padded to blocks of 64 mel frames (8 encoder frames)
MAX_SECONDS = getenv("PARAKEET_MAX_SECONDS", 30)
JIT_CACHE = getenv("PARAKEET_JIT_CACHE", "~/.cache/parakeet-tinygrad")  # "" disables; symbolic mode only
# position term: "sincos" (matmul form; much faster with a symbolic T) or "shift" (NeMo's rel_shift; faster with fixed T)
REL_POS = getenv("PARAKEET_RELPOS", "sincos" if SYMBOLIC else "shift")
DTYPES = {"float32": dtypes.float, "half": dtypes.half, "float16": dtypes.half, "bfloat16": dtypes.bfloat16}
# fp16 matches NeMo as closely as fp32 on LibriSpeech (see BLOG_NOTES.md) and is the fastest on Apple GPUs
DTYPE = DTYPES[getenv("PARAKEET_DTYPE", "half")]                  # encoder (LayerNorms always run in fp32)
DECODER_DTYPE = DTYPES[getenv("PARAKEET_DECODER_DTYPE", "half")]  # prediction-net / joint weight tables


@dataclass(frozen=True)
class ParakeetConfig:
  sample_rate: int = 16000
  n_fft: int = 512
  win_length: int = 400
  hop_length: int = 160
  n_mels: int = 128
  preemph: float = 0.97
  log_guard: float = 2**-24
  norm_eps: float = 1e-5
  d_model: int = 1024
  n_layers: int = 24
  n_heads: int = 8
  ff_expansion: int = 4
  conv_kernel: int = 9
  subsampling_channels: int = 256
  subsampling_factor: int = 8
  pred_hidden: int = 640
  pred_layers: int = 2
  joint_hidden: int = 640
  vocab_size: int = 1024
  durations: tuple[int, ...] = (0, 1, 2, 3, 4)
  max_symbols: int = 10

  @classmethod
  def from_nemo(cls, cfg: dict) -> "ParakeetConfig":
    pre, enc, dec, joint = cfg["preprocessor"], cfg["encoder"], cfg["decoder"], cfg["joint"]
    assert pre["normalize"] == "per_feature" and pre["window"] == "hann" and pre.get("pad_to", 0) == 0
    assert enc["self_attention_model"] == "rel_pos" and enc["subsampling"] == "dw_striding" and not enc["xscaling"]
    assert not enc["use_bias"] and cfg["decoding"]["model_type"] == "tdt"
    return cls(sample_rate=pre["sample_rate"], n_fft=pre["n_fft"], win_length=int(pre["window_size"] * pre["sample_rate"]),
               hop_length=int(pre["window_stride"] * pre["sample_rate"]), n_mels=pre["features"],
               d_model=enc["d_model"], n_layers=enc["n_layers"], n_heads=enc["n_heads"],
               ff_expansion=enc["ff_expansion_factor"], conv_kernel=enc["conv_kernel_size"],
               subsampling_channels=enc["subsampling_conv_channels"], subsampling_factor=enc["subsampling_factor"],
               pred_hidden=dec["prednet"]["pred_hidden"], pred_layers=dec["prednet"]["pred_rnn_layers"],
               joint_hidden=joint["jointnet"]["joint_hidden"], vocab_size=joint["num_classes"],
               durations=tuple(cfg["decoding"]["durations"]), max_symbols=cfg["decoding"]["greedy"]["max_symbols"])

  def encoded_length(self, n_frames: int) -> int:
    """Encoder frames for `n_frames` mel frames (NeMo's subsampling length formula: 3x conv k=3, s=2, p=1)."""
    for _ in range(int(math.log2(self.subsampling_factor))): n_frames = (n_frames - 1) // 2 + 1
    return n_frames


# ---------------------------------------------------------------- preprocessor

_DFT: dict[int, Tensor] = {}
def _dft_matrix(n_fft: int) -> Tensor:
  """(n_fft, 2 * bins) real-DFT basis: [cos | -sin]. Kept out of the module so it isn't part of the state dict."""
  if n_fft not in _DFT:
    n, k = np.arange(n_fft)[:, None], np.arange(n_fft // 2 + 1)[None, :]
    ang = 2 * np.pi * n * k / n_fft
    _DFT[n_fft] = Tensor(np.concatenate([np.cos(ang), -np.sin(ang)], axis=1).astype(np.float32)).realize()
  return _DFT[n_fft]


class Featurizer:
  """NeMo's FilterbankFeatures at inference: pre-emphasis, centred zero-padded STFT, power mel, log, per-feature norm.

  `window` and `fb` are loaded from the checkpoint, so they match NeMo bit for bit. The STFT is a DFT-as-matmul
  (tinygrad has no FFT op); 257 bins x 512 taps is small enough that this is cheap.
  """
  def __init__(self, cfg: ParakeetConfig):
    self.cfg = cfg
    self.window = Tensor.zeros(cfg.win_length)
    self.fb = Tensor.zeros(1, cfg.n_mels, cfg.n_fft // 2 + 1)

  def __call__(self, audio: Tensor, n_samples: Tensor | int | None = None, preemphasized: bool = False) -> Tensor:
    """audio: (L,) float32 at 16 kHz, zero-padded past `n_samples` -> (1, L // hop, n_mels), zero past the valid frames.

    Valid frames = n_samples // hop (NeMo's seq_len; NeMo's extra centred frame is masked to 0 and so is dropped here).
    """
    cfg = self.cfg
    L = audio.shape[0]
    T = L // cfg.hop_length
    if n_samples is None: n_samples = L
    n_frames = n_samples // cfg.hop_length
    if preemphasized: x = audio   # done on the host, already zero past n_samples (symbolic mode, see below)
    else:
      x = audio[:1].cat(audio[1:] - cfg.preemph * audio[:-1])
      x = (Tensor.arange(L) < n_samples).where(x, 0.0)  # NeMo masks pre-emphasised samples past the length
    x = x.pad((cfg.n_fft // 2, cfg.n_fft // 2))  # torch.stft(center=True, pad_mode="constant")
    frames = x.unfold(0, cfg.n_fft, cfg.hop_length)[:T]  # (T, n_fft)
    lpad = (cfg.n_fft - cfg.win_length) // 2  # torch.stft centres a short window inside n_fft
    window = self.window.pad((lpad, cfg.n_fft - cfg.win_length - lpad))
    spec = (frames * window) @ _dft_matrix(cfg.n_fft)
    bins = cfg.n_fft // 2 + 1
    power = spec[:, :bins].square() + spec[:, bins:].square()
    mel = (power @ self.fb[0].T + cfg.log_guard).log()  # (T, n_mels)
    valid = (Tensor.arange(T) < n_frames).unsqueeze(1)
    mean = valid.where(mel, 0.0).sum(axis=0, keepdim=True) / n_frames
    var = valid.where(mel - mean, 0.0).square().sum(axis=0, keepdim=True) / (n_frames - 1)
    return valid.where((mel - mean) / (var.sqrt() + cfg.norm_eps), 0.0).unsqueeze(0)


# ---------------------------------------------------------------- encoder

def pointwise(conv: nn.Conv1d | nn.Conv2d, x: Tensor, channel_axis: int = 1) -> Tensor:
  """A 1x1 convolution as a matmul over the channel axis (same result as `conv(x)`).

  tinygrad lowers convs through `_pool`, whose shape bookkeeping can't be simplified when the time axis is a
  symbolic expression such as 2*k; a matmul has no such conditions.
  """
  w = conv.weight.reshape(conv.weight.shape[0], conv.weight.shape[1])
  y = x.transpose(channel_axis, -1) @ w.T
  if conv.bias is not None: y = y + conv.bias
  return y.transpose(channel_axis, -1)


class DwStridingSubsampling:
  """8x time/frequency reduction: conv3x3/2 -> relu -> [depthwise conv3x3/2 -> pointwise -> relu] x2 -> linear."""
  def __init__(self, cfg: ParakeetConfig):
    c = cfg.subsampling_channels
    self.conv = {0: nn.Conv2d(1, c, 3, stride=2, padding=1),
                 2: nn.Conv2d(c, c, 3, stride=2, padding=1, groups=c), 3: nn.Conv2d(c, c, 1),
                 5: nn.Conv2d(c, c, 3, stride=2, padding=1, groups=c), 6: nn.Conv2d(c, c, 1)}
    freq = cfg.n_mels
    for _ in range(int(math.log2(cfg.subsampling_factor))): freq = (freq - 1) // 2 + 1
    self.out = nn.Linear(c * freq, cfg.d_model)

  @staticmethod
  def _conv_s2(conv: nn.Conv2d, x: Tensor) -> Tensor:
    """A stride-2 conv as stride 1 in time + stride 2 in frequency, then every other time step.

    Same result as `conv(x)`, but tinygrad's strided pooling can't prove its divisibility conditions when the time
    axis is symbolic; a stride-1 time axis avoids them. Time lengths are even (multiples of 8 frames in symbolic mode).
    """
    if not isinstance(x.shape[2], int) or x.shape[2] % 2 == 0:
      y = x.conv2d(conv.weight, conv.bias, groups=conv.groups, stride=(1, 2), padding=1)
      B, C, T, F = y.shape
      return y.reshape(B, C, T // 2, 2, F)[:, :, :, 0]
    return conv(x)

  def __call__(self, x: Tensor) -> Tensor:
    x = self._conv_s2(self.conv[0], x.unsqueeze(1)).relu()  # (B, C, T, F)
    x = pointwise(self.conv[3], self._conv_s2(self.conv[2], x)).relu()
    x = pointwise(self.conv[6], self._conv_s2(self.conv[5], x)).relu()
    B, C, T, F = x.shape
    return self.out(x.permute(0, 2, 1, 3).reshape(B, T, C * F))


_PE: dict[tuple[int, int], Tensor] = {}
PE_MAX_LEN = 10000  # encoder frames (13+ min of audio); NeMo's pos_emb_max_len is 5000 but it extends the table on demand

def rel_positional_encoding(T, d_model: int) -> Tensor:
  """Sinusoids for relative positions T-1 .. -(T-1), interleaved sin/cos as in NeMo's RelPositionalEncoding.

  Sliced out of one table for positions PE_MAX_LEN-1 .. -(PE_MAX_LEN-1), so T may be symbolic.
  """
  if (key := (PE_MAX_LEN, d_model)) not in _PE:
    pos = np.arange(PE_MAX_LEN - 1, -PE_MAX_LEN, -1, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * -(math.log(10000.0) / d_model))
    pe = np.zeros((2 * PE_MAX_LEN - 1, d_model), dtype=np.float32)
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * div), np.cos(pos * div)
    _PE[key] = Tensor(pe).unsqueeze(0).realize()
  return _PE[key][:, PE_MAX_LEN - T:PE_MAX_LEN + T - 1]


_SINCOS: dict[int, tuple[Tensor, Tensor]] = {}

def abs_sincos(T, d_model: int) -> tuple[Tensor, Tensor]:
  """sin(i*w_k), cos(i*w_k) for absolute positions i < T and NeMo's d_model/2 frequencies w_k: each (T, d_model/2)."""
  if d_model not in _SINCOS:
    ang = np.arange(PE_MAX_LEN, dtype=np.float64)[:, None] * \
          np.exp(np.arange(0, d_model, 2, dtype=np.float32) * -(math.log(10000.0) / d_model)).astype(np.float64)
    _SINCOS[d_model] = (Tensor(np.sin(ang).astype(np.float32)).realize(), Tensor(np.cos(ang).astype(np.float32)).realize())
  s, c = _SINCOS[d_model]
  return s[:T], c[:T]


class RelPositionMultiHeadAttention:
  """Transformer-XL style attention: content term (q+u)k^T plus a shifted position term (q+v)p^T."""
  def __init__(self, cfg: ParakeetConfig):
    d, self.h = cfg.d_model, cfg.n_heads
    self.dk = d // self.h
    self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d, bias=False) for _ in range(4))
    self.linear_pos = nn.Linear(d, d, bias=False)
    self.pos_bias_u, self.pos_bias_v = Tensor.zeros(self.h, self.dk), Tensor.zeros(self.h, self.dk)

  @staticmethod
  def rel_shift(x: Tensor) -> Tensor:
    """Transformer-XL relative shift: out[i, j] = x[i, j + T - 1 - i] for (T, P=2T-1) scores.

    NeMo's version is pad -> view (P+1, T) -> drop the first row -> view (T, P). That second view's element-count
    check, T*(2T-1) vs (2T-1)*T, can't be proven equal by tinygrad's simplifier when T is symbolic. The same result
    as one flat slice: after padding, out[i, j] is flat element T + i*P + j.
    """
    B, H, T, P = x.shape
    flat = x.pad((1, 0)).reshape(B, H, T * (P + 1))
    return flat[:, :, T:T + T * P].reshape(B, H, T, P)

  def position_scores_sincos(self, qv: Tensor) -> Tensor:
    """The position term (q+v)·p(i-j) without the (T, 2T-1) table or rel_shift.

    p(d) = W_pos·pe(d) with pe(d) = [sin(d·w_k), cos(d·w_k)] interleaved. Per head, qv_i·W_h·pe(i-j) = u_i·pe(i-j)
    with u_i = qv_i·W_h (d_model wide; a = u[0::2], b = u[1::2]). Expanding sin/cos of i-j:
      u_i·pe(i-j) = sum_k cos(j·w_k)·(a sin(i·w_k) + b cos(i·w_k)) + sin(j·w_k)·(b sin(i·w_k) - a cos(i·w_k))
    which is one (T, d_model) @ (d_model, T) matmul per head. Exact up to rounding, and every axis is T or d_model:
    with a symbolic T, the odd 2T-1 axis is what made the shift version ~5x slower.
    """
    B, H, T, _ = qv.shape
    d = self.linear_pos.weight.shape[1]
    u = qv @ self.linear_pos.weight.reshape(H, self.dk, d)  # (B, H, T, d)
    a, b = u.reshape(B, H, T, d // 2, 2)[..., 0], u.reshape(B, H, T, d // 2, 2)[..., 1]
    S, C = (t.cast(qv.dtype) for t in abs_sincos(T, d))
    left = (a * S + b * C).cat(b * S - a * C, dim=-1)  # (B, H, T, d)
    return left @ C.cat(S, dim=-1).T                    # (B, H, T, T)

  def __call__(self, x: Tensor, pos_emb: Tensor | None, key_mask: Tensor | None = None) -> Tensor:
    """key_mask: (1, 1, 1, T) bool, True for valid keys. pos_emb: NeMo's (1, 2T-1, d) table, or None for sincos."""
    B, T, _ = x.shape
    q = self.linear_q(x).reshape(B, T, self.h, self.dk)
    k = self.linear_k(x).reshape(B, T, self.h, self.dk).transpose(1, 2)
    v = self.linear_v(x).reshape(B, T, self.h, self.dk).transpose(1, 2)
    ac = (q + self.pos_bias_u).transpose(1, 2) @ k.transpose(2, 3)
    qv = (q + self.pos_bias_v).transpose(1, 2)
    if pos_emb is None: bd = self.position_scores_sincos(qv)
    else:
      p = self.linear_pos(pos_emb).reshape(1, -1, self.h, self.dk).transpose(1, 2)
      bd = self.rel_shift(qv @ p.transpose(2, 3))[:, :, :, :T]
    scores = (ac + bd) / math.sqrt(self.dk)
    if key_mask is not None: scores = key_mask.where(scores, -10000.0)  # NeMo's INF_VAL for masked scores
    return self.linear_out((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, -1))


class FeedForward:
  def __init__(self, cfg: ParakeetConfig):
    self.linear1 = nn.Linear(cfg.d_model, cfg.d_model * cfg.ff_expansion, bias=False)
    self.linear2 = nn.Linear(cfg.d_model * cfg.ff_expansion, cfg.d_model, bias=False)

  def __call__(self, x: Tensor) -> Tensor: return self.linear2(self.linear1(x).silu())


class ConvModule:
  """pointwise -> GLU -> depthwise conv1d -> BatchNorm (eval) -> SiLU -> pointwise, on (B, T, C)."""
  def __init__(self, cfg: ParakeetConfig):
    d = cfg.d_model
    self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=False)
    self.depthwise_conv = nn.Conv1d(d, d, cfg.conv_kernel, padding=(cfg.conv_kernel - 1) // 2, groups=d, bias=False)
    self.batch_norm = nn.BatchNorm(d)
    self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=False)

  def __call__(self, x: Tensor, time_mask: Tensor | None = None) -> Tensor:
    """time_mask: (1, 1, T) bool, True for valid frames; padded frames are zeroed before the depthwise conv (as NeMo)."""
    a, b = pointwise(self.pointwise_conv1, x.transpose(1, 2)).chunk(2, dim=1)
    x = a * b.sigmoid()  # GLU over channels
    if time_mask is not None: x = time_mask.where(x, 0.0)
    x = self.batch_norm(self.depthwise_conv(x)).silu()
    return pointwise(self.pointwise_conv2, x).transpose(1, 2)


class ConformerLayer:
  def __init__(self, cfg: ParakeetConfig):
    d = cfg.d_model
    self.norm_feed_forward1, self.feed_forward1 = nn.LayerNorm(d), FeedForward(cfg)
    self.norm_self_att, self.self_attn = nn.LayerNorm(d), RelPositionMultiHeadAttention(cfg)
    self.norm_conv, self.conv = nn.LayerNorm(d), ConvModule(cfg)
    self.norm_feed_forward2, self.feed_forward2 = nn.LayerNorm(d), FeedForward(cfg)
    self.norm_out = nn.LayerNorm(d)

  @staticmethod
  def _ln(norm: nn.LayerNorm, x: Tensor) -> Tensor:
    # in fp32: the residual stream reaches ~2e3, so its square overflows fp16's range in the variance
    return norm(x.cast(dtypes.float)).cast(x.dtype)

  def __call__(self, x: Tensor, pos_emb: Tensor, valid: Tensor | None = None) -> Tensor:
    x = x + 0.5 * self.feed_forward1(self._ln(self.norm_feed_forward1, x))
    x = x + self.self_attn(self._ln(self.norm_self_att, x), pos_emb, None if valid is None else valid.reshape(1, 1, 1, -1))
    x = x + self.conv(self._ln(self.norm_conv, x), None if valid is None else valid.reshape(1, 1, -1))
    x = x + 0.5 * self.feed_forward2(self._ln(self.norm_feed_forward2, x))
    return self._ln(self.norm_out, x)


class ConformerEncoder:
  def __init__(self, cfg: ParakeetConfig):
    self.cfg = cfg
    self.pre_encode = DwStridingSubsampling(cfg)
    self.layers = [ConformerLayer(cfg) for _ in range(cfg.n_layers)]

  def __call__(self, mel: Tensor, n_valid: Tensor | int | None = None) -> Tensor:
    """mel: (1, T, n_mels) -> (1, T', d_model). `n_valid` = valid encoder frames (None: all)."""
    x = self.pre_encode(mel)
    T = x.shape[1]
    pos_emb = None if REL_POS == "sincos" else rel_positional_encoding(T, self.cfg.d_model).cast(x.dtype)
    valid = None if n_valid is None else Tensor.arange(T) < n_valid
    for layer in self.layers: x = layer(x, pos_emb, valid)
    return x


# ---------------------------------------------------------------- decoder + joint

class LSTM:
  """Multi-layer LSTM step with NeMo/torch parameter names (weight_ih_l{n}, ...); gate order i, f, g, o."""
  def __init__(self, hidden: int, layers: int):
    self.hidden, self.layers = hidden, layers
    for n in range(layers):
      for name in ("weight_ih", "weight_hh"): setattr(self, f"{name}_l{n}", Tensor.zeros(4 * hidden, hidden))
      for name in ("bias_ih", "bias_hh"): setattr(self, f"{name}_l{n}", Tensor.zeros(4 * hidden))

  def __call__(self, x: Tensor, h: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """x: (B, H); h, c: (layers, B, H)."""
    hs, cs = [], []
    for n in range(self.layers):
      gates = x.linear(getattr(self, f"weight_ih_l{n}").T, getattr(self, f"bias_ih_l{n}")) + \
              h[n].linear(getattr(self, f"weight_hh_l{n}").T, getattr(self, f"bias_hh_l{n}"))
      i, f, g, o = gates.chunk(4, dim=-1)
      cn = f.sigmoid() * c[n] + i.sigmoid() * g.tanh()
      x = o.sigmoid() * cn.tanh()
      hs.append(x); cs.append(cn)
    return x, Tensor.stack(*hs), Tensor.stack(*cs)


class _DecRNN:
  def __init__(self, cfg: ParakeetConfig): self.lstm = LSTM(cfg.pred_hidden, cfg.pred_layers)


class PredictionNetwork:
  def __init__(self, cfg: ParakeetConfig):
    # blank_as_pad: the blank id (== vocab_size) is the embedding's padding row
    self.prediction = {"embed": nn.Embedding(cfg.vocab_size + 1, cfg.pred_hidden), "dec_rnn": _DecRNN(cfg)}

  def __call__(self, token: Tensor, h: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return self.prediction["dec_rnn"].lstm(self.prediction["embed"](token), h, c)


class JointNetwork:
  def __init__(self, cfg: ParakeetConfig):
    self.enc = nn.Linear(cfg.d_model, cfg.joint_hidden)
    self.pred = nn.Linear(cfg.pred_hidden, cfg.joint_hidden)
    self.joint_net = {2: nn.Linear(cfg.joint_hidden, cfg.vocab_size + 1 + len(cfg.durations))}

  def __call__(self, enc_proj: Tensor, pred_proj: Tensor) -> Tensor:
    """Takes already-projected encoder and prediction vectors (enc/pred Linear applied once, outside the loop)."""
    return self.joint_net[2]((enc_proj + pred_proj).relu())


# ---------------------------------------------------------------- model

def bucket_frames(n_frames: int) -> int:
  return max(BUCKET_FRAMES, -(-n_frames // BUCKET_FRAMES) * BUCKET_FRAMES)


class ParakeetTDT:
  def __init__(self, cfg: ParakeetConfig, build_modules: bool = True):
    self.cfg = cfg
    self.blank = cfg.vocab_size
    if build_modules: self._build_modules()

  def _build_modules(self):
    """The module tree (weight placeholders). Skipped on a JIT-cache hit: ~725 unrealized placeholder tensors would
    otherwise be walked by tinygrad on every realize, adding ~13 ms per call."""
    cfg = self.cfg
    self.preprocessor = {"featurizer": Featurizer(cfg)}
    self.encoder = ConformerEncoder(cfg)
    self.decoder = PredictionNetwork(cfg)
    self.joint = JointNetwork(cfg)

  @classmethod
  def from_pretrained(cls, path=None, dtype=None) -> tuple["ParakeetTDT", list[str]]:
    """dtype: encoder precision (default PARAKEET_DTYPE=half; float32|bfloat16). The front-end stays fp32.

    In symbolic mode with a JIT cache hit (see `_jit_cache_path`), the captured graphs (which embed their weights) are
    loaded instead and the 2.5 GB checkpoint is never read; weights load lazily if something else needs them.
    """
    from parakeet_tinygrad.weights import download, load_nemo_meta
    nemo_path = pathlib.Path(path or download())
    nemo_cfg, vocab = load_nemo_meta(nemo_path)
    model = cls(ParakeetConfig.from_nemo(nemo_cfg), build_modules=False)
    model.dtype, model._nemo_path, model._weights_loaded = dtype or DTYPE, nemo_path, False
    model._init_runtime()
    if not (SYMBOLIC and model._load_jit_cache()): model._ensure_weights()
    return model, vocab

  def _ensure_weights(self):
    """Load the checkpoint onto the device and build the decoder tables (once)."""
    if self._weights_loaded: return
    from parakeet_tinygrad.weights import load_nemo
    if "encoder" not in self.__dict__: self._build_modules()
    _, state_dict, _ = load_nemo(self._nemo_path)
    # the JITs and runtime tensors aren't module state; hide them from get_state_dict while loading
    runtime = {k: self.__dict__.pop(k) for k in list(self.__dict__) if k.startswith("_") and k != "_nemo_path"}
    try:
      load_state_dict(self, state_dict, strict=True, verbose=False)
      if self.dtype != dtypes.float:
        for v in get_state_dict(self.encoder).values():
          if dtypes.is_float(v.dtype): v.replace(v.cast(self.dtype).realize())
      Tensor.realize(*get_parameters(self))  # weights onto the device now, so no JIT ever captures disk->device copies
    finally: self.__dict__.update(runtime)
    self._build_tables()
    self._weights_loaded = True

  # ---- JIT cache (symbolic mode): captured graphs pickled to disk, so restarts skip the ~15 s capture

  def _jit_cache_path(self) -> pathlib.Path | None:
    if "_jit_cache_dir" not in self.__dict__: self._jit_cache_dir = self._compute_jit_cache_path()
    return self._jit_cache_dir

  def _compute_jit_cache_path(self) -> pathlib.Path | None:
    if not JIT_CACHE: return None
    import hashlib, importlib.metadata
    from tinygrad import Device
    try: tg = importlib.metadata.distribution("tinygrad").read_text("direct_url.json") or ""
    except Exception: tg = ""
    key = repr((tg, importlib.metadata.version("tinygrad"), Device.DEFAULT, self.dtype.name, DECODER_DTYPE.name, CHUNK, SYM_BLOCK,
                MAX_SECONDS, REL_POS, getenv("JITBEAM", 0), self._nemo_path.name, self._nemo_path.stat().st_size,
                pathlib.Path(__file__).read_bytes()))  # any change to this file invalidates the cache
    return pathlib.Path(JIT_CACHE).expanduser() / hashlib.sha256(key.encode()).hexdigest()[:20]

  def _load_jit_cache(self) -> bool:
    import pickle
    if (d := self._jit_cache_path()) is None or not (d / "decode.pkl").exists(): return False
    with open(d / "encode.pkl", "rb") as f: self._encode_sym = pickle.load(f)
    with open(d / "decode.pkl", "rb") as f: self._decode_sym = pickle.load(f)
    return True

  def _save_jit_cache(self):
    import os, pickle
    if self.__dict__.get("_jit_cache_saved") or self._decode_sym.captured is None or (d := self._jit_cache_path()) is None: return
    self._jit_cache_saved = True
    if (d / "decode.pkl").exists(): return
    d.mkdir(parents=True, exist_ok=True)
    for name, jit in (("encode", self._encode_sym), ("decode", self._decode_sym)):
      tmp = d / f"{name}.pkl.tmp{os.getpid()}"
      with open(tmp, "wb") as f: pickle.dump(jit, f, protocol=pickle.HIGHEST_PROTOCOL)
      tmp.rename(d / f"{name}.pkl")  # decode.pkl last: its presence marks a complete cache

  def _init_runtime(self):
    """JITs and decoder state buffers. Kept out of the module state (get_state_dict would walk into them)."""
    cfg = self.cfg
    assert cfg.durations == tuple(range(len(cfg.durations))), "duration index is used as the skip directly"
    self._encode_jits: dict[int, TinyJit] = {}
    self._decode_jits: dict[int, TinyJit] = {}
    if SYMBOLIC:
      self._max_blocks = -(-MAX_SECONDS * 100 // SYM_BLOCK)
      self._max_enc = self._max_blocks * SYM_BLOCK // cfg.subsampling_factor
      # pre-emphasis on the host: in-graph, its length mask `arange(L) < n` over a symbolic L lowers to an O(L^2)
      # reduction on older tinygrad (4.8 of 4.9 s for 11 s of audio on the 5090); in numpy it's one pass
      self._encode_sym = TinyJit(lambda a, n, e: self._encode(a, n, e, pad_to=self._max_enc, preemphasized=True))
      self._decode_sym = TinyJit(self._decode_chunk)
      # skip TinyJit's eager first call: weights are already on the device, and lowering the symbolic graph eagerly
      # costs as much as capturing it (~15 s), so capture straight away
      self._encode_sym.cnt = self._decode_sym.cnt = 1
    z = lambda *shape, dtype=dtypes.float: Tensor.zeros(*shape, dtype=dtype).contiguous().realize()
    # decoder state, updated in place by the decode graph: LSTM state, last token, frame pointer, symbols at frame
    self._h, self._c = z(cfg.pred_layers, 1, cfg.pred_hidden), z(cfg.pred_layers, 1, cfg.pred_hidden)
    self._g = z(1, cfg.joint_hidden)  # joint.pred(prediction output) for the current state
    self._token, self._t, self._sym = z(1, dtype=dtypes.int32), z(1, dtype=dtypes.int32), z(1, dtype=dtypes.int32)
    self._blank_t = Tensor([self.blank], dtype=dtypes.int32).realize()
    self._true_t, self._false_t = Tensor([True]).realize(), Tensor([False]).realize()

  def _build_tables(self):
    cfg = self.cfg
    # fused prediction-network tables for the decode graph (the per-step cost is reading these weights):
    #   layer 0 input gates = embed @ W_ih0^T + b_ih0 + b_hh0, precomputed per token -> a row lookup instead of a matmul
    #   layer n>0 gates     = [x | h] @ [W_ih | W_hh]^T + (b_ih + b_hh) -> one matmul instead of two
    lstm, ddt = self.decoder.prediction["dec_rnn"].lstm, DECODER_DTYPE
    w = lambda n, k: getattr(lstm, f"{k}_l{n}")
    self._etab = (self.decoder.prediction["embed"].weight @ w(0, "weight_ih").T + w(0, "bias_ih") + w(0, "bias_hh")).cast(ddt).realize()
    self._whh0 = w(0, "weight_hh").T.cast(ddt).contiguous().realize()
    self._wl = [w(n, "weight_ih").cat(w(n, "weight_hh"), dim=1).T.cast(ddt).contiguous().realize() for n in range(1, cfg.pred_layers)]
    self._bl = [(w(n, "bias_ih") + w(n, "bias_hh")).realize() for n in range(1, cfg.pred_layers)]
    self._wpred, self._bpred = self.joint.pred.weight.T.cast(ddt).contiguous().realize(), self.joint.pred.bias
    self._wout, self._bout = self.joint.joint_net[2].weight.T.cast(ddt).contiguous().realize(), self.joint.joint_net[2].bias
    # start-of-sequence state: the prediction network after consuming the blank, from zero state (same every utterance)
    self._start = tuple(x.contiguous().realize() for x in self._pred(self._blank_t, self._h, self._c))

  # ---- eager building blocks (used by the parity tests)

  def features(self, audio: Tensor) -> Tensor:
    self._ensure_weights()
    return self.preprocessor["featurizer"](audio)

  def encode(self, audio: Tensor) -> Tensor:
    """audio (L,) -> encoder output (1, T', d_model), unpadded and un-JIT'd."""
    self._ensure_weights()
    return self.encoder(self.features(audio))

  # ---- JIT'd inference

  def _encode(self, audio: Tensor, n_samples: Tensor, n_enc: Tensor, pad_to: int | None = None, preemphasized: bool = False) -> Tensor:
    mel = self.preprocessor["featurizer"](audio, n_samples, preemphasized)
    enc = self.encoder(mel.cast(self.dtype), n_enc).cast(dtypes.float)
    enc_proj = self.joint.enc(enc[0])  # (T', joint_hidden): every frame projected once for the joint
    # symbolic mode: pad to a fixed length so the decode graph has fixed shapes (its frame lookup is then constant-cost)
    if pad_to is not None: enc_proj = enc_proj.pad(((0, pad_to - enc_proj.shape[0]), None))
    return enc_proj.realize()

  def _pred(self, token: Tensor, h: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    out, h2, c2 = self.decoder(token, h, c)
    return self.joint.pred(out), h2, c2

  def _pred_fused(self, token: Tensor, h: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Same as `_pred`, on the fused tables built in `_build_tables`."""
    mm = lambda x, w: (x.cast(w.dtype) @ w).cast(dtypes.float)
    hs, cs = [], []
    x = None
    for n in range(self.cfg.pred_layers):
      gates = self._etab[token].cast(dtypes.float) + mm(h[n], self._whh0) if n == 0 else \
              mm(x.cat(h[n], dim=-1), self._wl[n - 1]) + self._bl[n - 1]
      i, f, g, o = gates.chunk(4, dim=-1)
      cn = f.sigmoid() * c[n] + i.sigmoid() * g.tanh()
      x = o.sigmoid() * cn.tanh()
      hs.append(x); cs.append(cn)
    return mm(x, self._wpred) + self._bpred, Tensor.stack(*hs), Tensor.stack(*cs)

  def _joint_fused(self, enc_proj_t: Tensor, g: Tensor) -> Tensor:
    return ((enc_proj_t + g).relu().cast(self._wout.dtype) @ self._wout).cast(dtypes.float) + self._bout

  def _decode_chunk(self, enc_proj: Tensor, n_enc: Tensor, reset: Tensor) -> Tensor:
    """CHUNK greedy TDT steps, NeMo's GreedyTDTInfer rule, entirely on device.

    Returns (CHUNK + 1, 3) int32 rows of (token or -1, frame, skip); the last row is (-1, final frame, 0).
    Steps past the end (t >= n_enc) are no-ops.
    """
    cfg = self.cfg
    n_tok, T = cfg.vocab_size + 1, enc_proj.shape[0]
    # reset (1,) bool: start a new utterance from the start-of-sequence state. Doing this inside the graph keeps the
    # decoder state private to the JIT, so a pickled JIT works on its own in a new process
    r3, r2 = reset.reshape(1, 1, 1), reset.reshape(1, 1)
    g0, h0, c0 = self._start
    h, c, g = r3.where(h0, self._h), r3.where(c0, self._c), r2.where(g0, self._g)
    token, t, sym = reset.where(self.blank, self._token), reset.where(0, self._t), reset.where(0, self._sym)
    frames = Tensor.arange(T).reshape(1, T)
    rows = []
    for _ in range(CHUNK):
      active = t < n_enc
      f = ((frames == t.reshape(1, 1)).float() @ enc_proj)  # (1, joint_hidden): encoder frame t
      logits = self._joint_fused(f, g)[0]
      k = logits[:n_tok].argmax().reshape(1).cast(dtypes.int32)
      skip = logits[n_tok:].argmax().reshape(1).cast(dtypes.int32)
      emit = active & (k != self.blank)
      rows.append(Tensor.stack(emit.where(k, -1), t, skip, dim=1))
      # the prediction network only advances when a token is emitted
      g2, h2, c2 = self._pred_fused(k, h, c)
      h, c = emit.reshape(1, 1, 1).where(h2, h), emit.reshape(1, 1, 1).where(c2, c)
      g, token = emit.reshape(1, 1).where(g2, g), emit.where(k, token)
      # frame pointer: advance by skip; after max_symbols at one frame, force one extra frame
      sym1 = sym + 1
      extra = (sym1 == cfg.max_symbols).cast(dtypes.int32)
      t_next = t + skip + extra
      sym_next = ((skip > 0) | (extra > 0)).where(0, sym1)
      t, sym = active.where(t_next, t), active.where(sym_next, sym)
    rows.append(Tensor.stack(t.full_like(-1), t, t.zeros_like(), dim=1))
    out = Tensor.cat(*rows)
    Tensor.realize(out, self._h.assign(h), self._c.assign(c), self._g.assign(g), self._token.assign(token),
                   self._t.assign(t), self._sym.assign(sym))
    return out

  def transcribe_tokens(self, audio: np.ndarray) -> list[tuple[int, int, int]]:
    """audio: float32 (L,) at 16 kHz -> [(token, frame, duration)]."""
    if len(audio) // self.cfg.hop_length < 2: return []  # per-feature std needs >= 2 frames (NeMo raises here)
    fits = len(audio) // self.cfg.hop_length <= MAX_SECONDS * 100
    return self._transcribe_symbolic(audio) if SYMBOLIC and fits else self._transcribe_bucketed(audio)

  def _decode_loop(self, decode: TinyJit, enc_proj: Tensor, n_enc: int, n_enc_t: Tensor) -> list[tuple[int, int, int]]:
    hyp: list[tuple[int, int, int]] = []
    reset = self._true_t
    while True:
      rows = decode(enc_proj, n_enc_t, reset).numpy()
      reset = self._false_t
      hyp.extend((int(k), int(t), int(d)) for k, t, d in rows[:-1] if k >= 0)
      if rows[-1, 1] >= n_enc: return hyp

  def _transcribe_symbolic(self, audio: np.ndarray) -> list[tuple[int, int, int]]:
    """One JIT for all lengths: the audio buffer is sliced to a variable number of 64-frame blocks.

    Pre-emphasis is applied on the host and the buffer is zero past `n_samples`, so the graph needs no length mask
    over the raw samples (on older tinygrad that mask, an `arange` over a symbolic length, became an O(L^2) kernel).
    """
    audio_sym, n_samples_t, n_enc_t, n_enc = self._symbolic_inputs(audio)
    if self._decode_sym.captured is None: self._ensure_weights()  # about to capture
    enc_proj = self._encode_sym(audio_sym, n_samples_t, n_enc_t)
    hyp = self._decode_loop(self._decode_sym, enc_proj, n_enc, n_enc_t)
    self._save_jit_cache()
    return hyp

  def _symbolic_inputs(self, audio: np.ndarray) -> tuple[Tensor, Tensor, Tensor, int]:
    """The symbolic graph's inputs: (pre-emphasised audio viewed through the symbolic length, n_samples, n_enc, n_enc)."""
    cfg = self.cfg
    n_samples = len(audio)
    n_frames = n_samples // cfg.hop_length
    n_enc = cfg.encoded_length(n_frames)
    blocks = max(1, -(-n_frames // SYM_BLOCK))
    # inputs are plain host->device copies (no eager kernels): a fresh buffer of exactly the padded length, viewed through
    # the symbolic length. (An assign into a persistent buffer was an eager kernel, ~1.5-5.5 ms per call.)
    # full max-length buffer: older tinygrad checks a symbolic shrink against the variable's max, not its bound value
    padded = np.zeros(self._max_blocks * SYM_BLOCK * cfg.hop_length + cfg.hop_length - 1, dtype=np.float32)
    padded[:1], padded[1:n_samples] = audio[:1], audio[1:] - np.float32(cfg.preemph) * audio[:-1]   # pre-emphasis, zero past n
    j = Variable("blocks", 1, self._max_blocks).bind(blocks)
    audio_sym = Tensor(padded).realize()[:j * (SYM_BLOCK * cfg.hop_length) + cfg.hop_length - 1]
    n_samples_t, n_enc_t = (Tensor(np.array([v], dtype=np.int32)).realize() for v in (n_samples, n_enc))
    return audio_sym, n_samples_t, n_enc_t, n_enc

  def _transcribe_bucketed(self, audio: np.ndarray) -> list[tuple[int, int, int]]:
    self._ensure_weights()
    cfg = self.cfg
    n_samples = len(audio)
    n_frames = n_samples // cfg.hop_length
    Tb = bucket_frames(n_frames)
    n_enc = cfg.encoded_length(n_frames)
    padded = np.zeros(Tb * cfg.hop_length + cfg.hop_length - 1, dtype=np.float32)  # still Tb frames, never drops samples
    padded[:n_samples] = audio
    if Tb not in self._encode_jits: self._encode_jits[Tb], self._decode_jits[Tb] = TinyJit(self._encode), TinyJit(self._decode_chunk)
    n_enc_t = Tensor([n_enc], dtype=dtypes.int32).realize()
    enc_proj = self._encode_jits[Tb](Tensor(padded).realize(), Tensor([n_samples], dtype=dtypes.int32).realize(), n_enc_t)
    return self._decode_loop(self._decode_jits[Tb], enc_proj, n_enc, n_enc_t)

  def transcribe(self, audio: np.ndarray, vocab: list[str]) -> str:
    return detokenize([k for k, _, _ in self.transcribe_tokens(np.asarray(audio, dtype=np.float32))], vocab)

  # ---- reference (un-JIT'd, step-at-a-time) decoder, kept for tests

  def decode(self, enc: Tensor) -> list[tuple[int, int, int]]:
    """Greedy TDT decoding, same rule as NeMo's GreedyTDTInfer, one host round-trip per step."""
    self._ensure_weights()
    cfg = self.cfg
    enc_proj = self.joint.enc(enc[0]).realize()
    # (g, h, c) = prediction output and LSTM state after consuming the last emitted token (start: the blank)
    zeros = Tensor.zeros(cfg.pred_layers, 1, cfg.pred_hidden).contiguous()
    g, h, c = (x.realize() for x in self._pred(Tensor([self.blank], dtype=dtypes.int32), zeros, zeros))
    hyp, t = [], 0
    while t < enc_proj.shape[0]:
      symbols = 0
      while symbols < cfg.max_symbols:
        logits = self.joint(enc_proj[t:t + 1], g)[0].numpy()
        k, skip = int(logits[:cfg.vocab_size + 1].argmax()), cfg.durations[int(logits[cfg.vocab_size + 1:].argmax())]
        if k != self.blank:
          hyp.append((k, t, skip))
          g, h, c = (x.realize() for x in self._pred(Tensor([k], dtype=dtypes.int32), h, c))
        symbols += 1
        t += skip
        if skip != 0: break
      if symbols == cfg.max_symbols: t += 1
    return hyp


def detokenize(tokens: list[int], vocab: list[str]) -> str:
  """SentencePiece pieces -> text ('▁' marks a word start)."""
  return "".join(vocab[t] for t in tokens).replace("▁", " ").strip()
