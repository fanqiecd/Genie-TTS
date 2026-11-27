"""Audio post-processing, WSOLA speed adjustment, and multi-format encoding utilities."""

from __future__ import annotations

import base64
import io
import struct
import wave
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr

NATIVE_SAMPLE_RATE = 32000
CHANNELS = 1
BYTES_PER_SAMPLE = 2

SUPPORTED_OUTPUT_FORMATS = ("wav", "mp3", "flac", "ogg", "opus", "pcm")
STREAMABLE_CHUNK_FORMATS = ("pcm", "wav", "mp3")
OPUS_VALID_SAMPLE_RATES = (8000, 12000, 16000, 24000, 48000)

FORMAT_MIME_TYPES: Dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "opus": "audio/ogg; codecs=opus",
    "pcm": "audio/pcm",
}

FORMAT_EXTENSIONS: Dict[str, str] = {
    "wav": "wav",
    "mp3": "mp3",
    "flac": "flac",
    "ogg": "ogg",
    "opus": "opus",
    "pcm": "pcm",
}

FORMAT_ALIASES: Dict[str, str] = {
    "wav": "wav",
    "wave": "wav",
    "mp3": "mp3",
    "mpeg": "mp3",
    "flac": "flac",
    "ogg": "ogg",
    "vorbis": "ogg",
    "opus": "opus",
    "pcm": "pcm",
    "raw": "pcm",
    "s16le": "pcm",
}

MIN_SPEED = 0.25
MAX_SPEED = 4.0
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000


def normalize_output_format(fmt: Optional[str], default: str = "wav") -> str:
    """Normalize format alias to a canonical output format name."""
    if not fmt:
        return default
    key = fmt.strip().lower().lstrip(".")
    canonical = FORMAT_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported response_format '{fmt}'. Supported formats: {', '.join(SUPPORTED_OUTPUT_FORMATS)}"
        )
    return canonical


def resolve_sample_rate(
    fmt: str,
    requested_sr: Optional[int] = None,
    *,
    native_sample_rate: int = NATIVE_SAMPLE_RATE,
) -> int:
    """Validate and resolve the target sample rate for a given output format."""
    if fmt == "opus":
        if requested_sr is None:
            return 24000
        if requested_sr not in OPUS_VALID_SAMPLE_RATES:
            raise ValueError(
                f"Sample rate {requested_sr} is not supported by Opus. "
                f"Valid Opus sample rates: {', '.join(str(r) for r in OPUS_VALID_SAMPLE_RATES)}"
            )
        return requested_sr

    if requested_sr is None:
        return int(native_sample_rate)
    if not (MIN_SAMPLE_RATE <= requested_sr <= MAX_SAMPLE_RATE):
        raise ValueError(
            f"Sample rate {requested_sr} out of range [{MIN_SAMPLE_RATE}, {MAX_SAMPLE_RATE}]."
        )
    return int(requested_sr)


def audio_duration_ms(num_samples: int, sample_rate: int) -> int:
    """Compute integer audio duration in milliseconds."""
    if num_samples <= 0 or sample_rate <= 0:
        return 0
    return int(round((num_samples / float(sample_rate)) * 1000.0))


def make_silence(duration_ms: int, sample_rate: int = NATIVE_SAMPLE_RATE) -> np.ndarray:
    """Generate a mono float32 silence segment."""
    if duration_ms <= 0:
        return np.zeros(0, dtype=np.float32)
    n_samples = int(round((duration_ms / 1000.0) * sample_rate))
    return np.zeros(max(0, n_samples), dtype=np.float32)


def time_stretch_wsola(
    audio: np.ndarray,
    speed: float,
    sample_rate: int = NATIVE_SAMPLE_RATE,
) -> np.ndarray:
    """Pitch-preserving WSOLA time-stretching in pure NumPy.

    ``speed > 1.0`` makes speech faster (shorter); ``speed < 1.0`` makes speech slower (longer).
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0 or abs(speed - 1.0) < 1e-3:
        return arr

    if not (MIN_SPEED <= speed <= MAX_SPEED):
        raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed}")

    win_len = max(128, int(round(sample_rate * 0.032)))
    if win_len % 2 != 0:
        win_len += 1
    syn_hop = win_len // 2
    delta = max(32, win_len // 4)

    n_in = arr.size
    if n_in < win_len * 2:
        target_len = max(1, int(round(n_in / speed)))
        x_old = np.linspace(0.0, 1.0, n_in, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    ana_hop = syn_hop * float(speed)
    n_out_expected = max(win_len, int(round(n_in / speed)))
    n_frames = max(1, int(np.floor((n_in - win_len) / ana_hop)) + 1)

    window = np.hanning(win_len + 1)[:-1].astype(np.float32)
    out_len = (n_frames - 1) * syn_hop + win_len
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    # First frame directly from start
    out[:win_len] += arr[:win_len] * window
    norm[:win_len] += window
    prev_pos = 0

    max_start = n_in - win_len
    for k in range(1, n_frames):
        nominal = int(round(k * ana_hop))
        if nominal > max_start:
            nominal = max_start

        ref_start = prev_pos + syn_hop
        if ref_start + syn_hop <= n_in:
            ref = arr[ref_start : ref_start + syn_hop]
            low = max(0, nominal - delta)
            high = min(max_start, nominal + delta)
            if high > low:
                search_seg = arr[low : high + syn_hop]
                if search_seg.size >= ref.size:
                    corr = np.correlate(search_seg, ref, mode="valid")
                    best_pos = low + int(np.argmax(corr))
                else:
                    best_pos = nominal
            else:
                best_pos = nominal
        else:
            best_pos = nominal

        out_pos = k * syn_hop
        out[out_pos : out_pos + win_len] += arr[best_pos : best_pos + win_len] * window
        norm[out_pos : out_pos + win_len] += window
        prev_pos = best_pos

    valid = norm > 1e-6
    out[valid] /= norm[valid]
    if out.size > n_out_expected:
        out = out[:n_out_expected]
    return np.clip(out, -1.0, 1.0)


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Peak-normalize mono float32 audio safely without amplifying silence."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        return arr
    scale = target_peak / peak
    return np.clip(arr * scale, -1.0, 1.0)


def postprocess_audio(
    audio: np.ndarray,
    *,
    speed: float = 1.0,
    source_sample_rate: int = NATIVE_SAMPLE_RATE,
    target_sample_rate: int = NATIVE_SAMPLE_RATE,
    normalize: bool = False,
) -> np.ndarray:
    """Apply optional speed stretching, peak normalization, and resampling."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    if abs(speed - 1.0) >= 1e-3:
        arr = time_stretch_wsola(arr, speed=speed, sample_rate=source_sample_rate)

    if normalize:
        arr = normalize_audio(arr)

    if target_sample_rate != source_sample_rate:
        arr = soxr.resample(arr, source_sample_rate, target_sample_rate, quality="hq").astype(np.float32)

    return np.clip(arr, -1.0, 1.0)


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert float32 [-1.0, 1.0] mono audio to little-endian signed 16-bit PCM bytes."""
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (arr * 32767.0).astype("<i2").tobytes()


def make_streaming_wav_header(
    sample_rate: int = NATIVE_SAMPLE_RATE,
    channels: int = CHANNELS,
    bits_per_sample: int = 16,
) -> bytes:
    """Build a 44-byte streaming RIFF WAV header with unknown length (0xFFFFFFFF)."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    unknown_size = 0xFFFFFFFF
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        unknown_size,
        b"WAVE",
        b"fmt ",
        16,  # PCM fmt chunk size
        1,  # AudioFormat = PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        unknown_size,
    )


def encode_audio(
    audio: np.ndarray,
    fmt: str = "wav",
    sample_rate: int = NATIVE_SAMPLE_RATE,
) -> bytes:
    """Encode mono float32 audio into the requested output format."""
    canonical = normalize_output_format(fmt)
    arr = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)

    if canonical == "pcm":
        return float32_to_pcm16(arr)

    if canonical == "wav":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(BYTES_PER_SAMPLE)
            wf.setframerate(sample_rate)
            wf.writeframes(float32_to_pcm16(arr))
        return buf.getvalue()

    buf = io.BytesIO()
    if canonical == "mp3":
        sf.write(buf, arr, sample_rate, format="MP3", subtype="MPEG_LAYER_III")
    elif canonical == "flac":
        sf.write(buf, arr, sample_rate, format="FLAC", subtype="PCM_16")
    elif canonical == "ogg":
        sf.write(buf, arr, sample_rate, format="OGG", subtype="VORBIS")
    elif canonical == "opus":
        sf.write(buf, arr, sample_rate, format="OGG", subtype="OPUS")
    else:
        raise ValueError(f"Unsupported format: {canonical}")
    return buf.getvalue()


def encode_stream_chunk(
    audio: np.ndarray,
    fmt: str,
    sample_rate: int,
    is_first: bool,
) -> bytes:
    """Encode an incremental sentence audio chunk for low-latency streaming."""
    canonical = normalize_output_format(fmt)
    if canonical == "pcm":
        return float32_to_pcm16(audio)
    if canonical == "wav":
        pcm = float32_to_pcm16(audio)
        return (make_streaming_wav_header(sample_rate) + pcm) if is_first else pcm
    if canonical == "mp3":
        # MPEG Layer III frames at constant sample rate concatenate cleanly across chunks.
        return encode_audio(audio, fmt="mp3", sample_rate=sample_rate)
    return encode_audio(audio, fmt=canonical, sample_rate=sample_rate)


def detect_audio_extension(raw_bytes: bytes, hint: Optional[str] = None) -> str:
    """Determine a supported audio file extension from an explicit hint or magic bytes."""
    if hint:
        cleaned = hint.strip().lower()
        if "." in cleaned:
            ext = "." + cleaned.rsplit(".", 1)[-1]
        else:
            ext = f".{cleaned}"
        if ext in {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}:
            return ext

    header = raw_bytes[:12]
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return ".wav"
    if header.startswith(b"fLaC"):
        return ".flac"
    if header.startswith(b"OggS"):
        return ".ogg"
    if header.startswith(b"FORM") and header[8:12] in (b"AIFF", b"AIFC"):
        return ".aiff"
    if header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".wav"


def decode_base64_audio(
    audio_b64: str,
    format_hint: Optional[str] = None,
    max_bytes: int = 20 * 1024 * 1024,
) -> Tuple[bytes, str]:
    """Decode base64 (or data URI) audio payload and infer its file extension."""
    payload = audio_b64.strip()
    inferred_hint = format_hint
    if payload.startswith("data:") and "," in payload:
        meta, payload = payload.split(",", 1)
        if not inferred_hint and "audio/" in meta:
            mime_sub = meta.split("audio/", 1)[1].split(";", 1)[0].strip().lower()
            mime_map = {"mpeg": "mp3", "x-wav": "wav", "wav": "wav", "flac": "flac", "ogg": "ogg", "aiff": "aiff"}
            inferred_hint = mime_map.get(mime_sub, mime_sub)

    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 audio payload: {exc}") from exc

    if not raw:
        raise ValueError("Decoded base64 audio payload is empty.")
    if len(raw) > max_bytes:
        raise ValueError(f"Uploaded audio exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")

    ext = detect_audio_extension(raw, hint=inferred_hint)
    return raw, ext
