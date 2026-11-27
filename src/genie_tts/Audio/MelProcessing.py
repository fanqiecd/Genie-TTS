"""Pure-NumPy Mel spectrogram, STFT, and RoPE helpers matching upstream GPT-SoVITS V4/V5.

Zero PyTorch / librosa dependencies:
- Exact Slaney-scale Mel filterbank matching ``librosa.filters.mel(..., htk=False, norm='slaney')``.
- Exact periodic Hann window and reflect-padded STFT matching ``mel_spectrogram_torch(..., center=False)``.
- Exact F5-TTS / x-transformers 64-dim RoPE cosine/sine frequency tables and sinusoidal ``freqs_cis``.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Tuple

import numpy as np

SPEC_MIN = -12.0
SPEC_MAX = 2.0


def norm_spec(x: np.ndarray) -> np.ndarray:
    """Normalize log-Mel spectrogram from [SPEC_MIN, SPEC_MAX] to [-1, 1]."""
    return ((x - SPEC_MIN) / (SPEC_MAX - SPEC_MIN) * 2.0 - 1.0).astype(np.float32, copy=False)


def denorm_spec(x: np.ndarray) -> np.ndarray:
    """Denormalize CFM Mel output from [-1, 1] back to log-Mel scale for HiFi-GAN vocoder."""
    return ((x + 1.0) / 2.0 * (SPEC_MAX - SPEC_MIN) + SPEC_MIN).astype(np.float32, copy=False)


def _hz_to_mel_slaney(frequencies: np.ndarray) -> np.ndarray:
    """Exact Slaney Hz -> Mel conversion matching librosa.hz_to_mel(htk=False)."""
    freqs = np.asanyarray(frequencies, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    mels = (freqs - f_min) / f_sp
    log_mask = freqs >= min_log_hz
    if np.any(log_mask):
        mels = np.where(log_mask, min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Exact Slaney Mel -> Hz conversion matching librosa.mel_to_hz(htk=False)."""
    m = np.asanyarray(mels, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    freqs = f_min + f_sp * m
    log_mask = m >= min_log_mel
    if np.any(log_mask):
        freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)
    return freqs


@functools.lru_cache(maxsize=16)
def build_mel_filterbank(
    sampling_rate: int = 32000,
    n_fft: int = 1280,
    num_mels: int = 100,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Compute Slaney-normalized Mel filterbank ``[num_mels, n_fft // 2 + 1]`` matching ``librosa.filters.mel``."""
    resolved_fmax = float(sampling_rate) / 2.0 if fmax is None else float(fmax)
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, float(sampling_rate) / 2.0, n_freqs, dtype=np.float64)

    min_mel = float(_hz_to_mel_slaney(np.array([fmin], dtype=np.float64))[0])
    max_mel = float(_hz_to_mel_slaney(np.array([resolved_fmax], dtype=np.float64))[0])
    mel_pts = np.linspace(min_mel, max_mel, num_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz_slaney(mel_pts)

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]

    weights = np.zeros((num_mels, n_freqs), dtype=np.float64)
    for i in range(num_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization
    enorm = 2.0 / (mel_f[2 : num_mels + 2] - mel_f[:num_mels])
    weights *= enorm[:, None]
    return np.ascontiguousarray(weights.astype(np.float32))


@functools.lru_cache(maxsize=16)
def _periodic_hann_window(win_size: int) -> np.ndarray:
    """Periodic Hann window matching ``torch.hann_window(win_size, periodic=True)``."""
    n = np.arange(win_size, dtype=np.float64)
    return np.ascontiguousarray((0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(win_size))).astype(np.float32))


def _reflect_pad_1d(y: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return y
    if y.shape[-1] <= 1:
        return np.pad(y, ((0, 0), (pad, pad)), mode="edge")
    # Guard against very short signals where pad >= len(y)
    if pad >= y.shape[-1]:
        return np.pad(y, ((0, 0), (pad, pad)), mode="reflect")
    return np.pad(y, ((0, 0), (pad, pad)), mode="reflect")


def stft_magnitude(
    y: np.ndarray,
    *,
    n_fft: int,
    hop_size: int,
    win_size: int,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute reflect-padded STFT magnitude matching upstream ``mel_processing.mel_spectrogram_torch``."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        arr = arr.reshape(1, -1)

    pad = (n_fft - hop_size) // 2
    padded = _reflect_pad_1d(arr, pad)
    batch, length = padded.shape
    if length < n_fft:
        padded = np.pad(padded, ((0, 0), (0, n_fft - length)), mode="constant")
        length = n_fft

    n_frames = 1 + (length - n_fft) // hop_size
    window = _periodic_hann_window(win_size)
    if win_size < n_fft:
        left = (n_fft - win_size) // 2
        win_full = np.zeros(n_fft, dtype=np.float32)
        win_full[left : left + win_size] = window
    else:
        win_full = window

    # Zero-copy strided frame view: [B, n_frames, n_fft]
    b_stride, t_stride = padded.strides
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(batch, n_frames, n_fft),
        strides=(b_stride, hop_size * t_stride, t_stride),
    )
    windowed = frames * win_full[None, None, :]
    spec_complex = np.fft.rfft(windowed, n=n_fft, axis=-1)
    mag = np.sqrt(spec_complex.real * spec_complex.real + spec_complex.imag * spec_complex.imag + eps)
    # Transpose to [B, n_fft // 2 + 1, n_frames]
    return np.ascontiguousarray(np.transpose(mag, (0, 2, 1)).astype(np.float32))


def mel_spectrogram_v4(audio_32k: np.ndarray) -> np.ndarray:
    """Compute exact 100-band log-Mel spectrogram for GPT-SoVITS V4 / V5 (32kHz input, 100Hz frames)."""
    mag = stft_magnitude(audio_32k, n_fft=1280, hop_size=320, win_size=1280, eps=1e-8)
    mel_basis = build_mel_filterbank(sampling_rate=32000, n_fft=1280, num_mels=100, fmin=0.0, fmax=None)
    # mel_basis: [100, 641], mag: [B, 641, T] -> [B, 100, T]
    mel = np.einsum("mf,bft->bmt", mel_basis, mag, optimize=True)
    return np.ascontiguousarray(np.log(np.maximum(mel, 1e-5)).astype(np.float32))


def precompute_dit_rope(seq_len: int, dim_head: int = 64, base: float = 10000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute x-transformers RotaryEmbedding (cos, sin) of shape ``[1, seq_len, dim_head]``.

    Matches ``RotaryEmbedding(dim_head).forward_from_seq_len(seq_len)`` with interleaved pairs
    ``[f0, f0, f1, f1, ..., f_{d/2-1}, f_{d/2-1}]``.
    """
    inv_freq = 1.0 / (base ** (np.arange(0, dim_head, 2, dtype=np.float64) / float(dim_head)))
    t = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(t, inv_freq)  # [seq_len, dim_head // 2]
    freqs_interleaved = np.repeat(freqs, 2, axis=-1)  # [seq_len, dim_head]
    cos = np.cos(freqs_interleaved)[None, :, :].astype(np.float32)
    sin = np.sin(freqs_interleaved)[None, :, :].astype(np.float32)
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


def precompute_text_freqs_cis(dim: int = 512, max_pos: int = 4096, theta: float = 10000.0) -> np.ndarray:
    """Precompute ``TextEmbedding.freqs_cis`` matching ``f5_tts.model.modules.precompute_freqs_cis``."""
    freqs = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64)[: (dim // 2)] / float(dim)))
    t = np.arange(max_pos, dtype=np.float64)
    outer = np.outer(t, freqs)
    cos = np.cos(outer)
    sin = np.sin(outer)
    return np.ascontiguousarray(np.concatenate([cos, sin], axis=-1).astype(np.float32))
