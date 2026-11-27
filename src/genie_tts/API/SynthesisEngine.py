"""Thread-safe TTS synthesis engine, sentence streaming, and runtime metrics."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from ..Audio.ReferenceAudio import ReferenceAudio
from ..Core.Inference import tts_client
from ..ModelManager import model_manager
from ..Utils.Shared import context
from ..Utils.TextSplitter import TextSplitter
from .AudioCodec import (
    NATIVE_SAMPLE_RATE,
    audio_duration_ms,
    encode_audio,
    make_silence,
    normalize_output_format,
    postprocess_audio,
    resolve_sample_rate,
)

logger = logging.getLogger(__name__)

_default_splitter = TextSplitter()


@dataclass
class SynthesisResult:
    audio_bytes: bytes
    audio_float: np.ndarray
    response_format: str
    sample_rate: int
    duration_ms: int
    synthesis_time_ms: int
    rtf: float
    sentences: int


class ServiceMetrics:
    """Thread-safe runtime metrics collector for observability endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at: float = time.time()
        self.total_requests: int = 0
        self.completed_requests: int = 0
        self.failed_requests: int = 0
        self.active_requests: int = 0
        self.total_audio_duration_ms: int = 0
        self.total_synthesis_time_ms: int = 0

    def record_start(self) -> None:
        with self._lock:
            self.total_requests += 1
            self.active_requests += 1

    def record_success(self, duration_ms: int, synthesis_time_ms: int) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.completed_requests += 1
            self.total_audio_duration_ms += max(0, duration_ms)
            self.total_synthesis_time_ms += max(0, synthesis_time_ms)

    def record_failure(self) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.failed_requests += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            avg_rtf = (
                round(self.total_synthesis_time_ms / self.total_audio_duration_ms, 4)
                if self.total_audio_duration_ms > 0
                else 0.0
            )
            return {
                "uptime_seconds": round(time.time() - self.started_at, 2),
                "total_requests": self.total_requests,
                "completed_requests": self.completed_requests,
                "failed_requests": self.failed_requests,
                "active_requests": self.active_requests,
                "total_audio_duration_ms": self.total_audio_duration_ms,
                "total_synthesis_time_ms": self.total_synthesis_time_ms,
                "average_rtf": avg_rtf,
            }


def split_text_sentences(text: str, split_sentence: bool = True) -> List[str]:
    """Split input text into synthesizable sentence chunks."""
    stripped = text.strip()
    if not stripped:
        return []
    if not split_sentence:
        return [stripped]
    parts = [s.strip() for s in _default_splitter.split(stripped) if s and s.strip()]
    return parts if parts else [stripped]


class SynthesisEngine:
    """Serializes ONNX TTS synthesis cleanly while yielding per-sentence float32 audio."""

    def __init__(self, lock: Optional[threading.Lock] = None) -> None:
        self.lock: threading.Lock = lock if lock is not None else threading.Lock()
        self.metrics = ServiceMetrics()

    def iter_sentence_audio(
        self,
        *,
        voice_key: str,
        text: str,
        ref_config: Dict[str, str],
        split_sentence: bool = True,
        speed: float = 1.0,
        target_sample_rate: Optional[int] = None,
        normalize: bool = False,
        pause_ms: int = 0,
        sample_steps: Optional[int] = None,
        cfg_rate: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        on_sentence_done: Optional[Callable[[int, int, str, int], None]] = None,
    ) -> Iterator[Tuple[int, str, np.ndarray]]:
        """Yield ``(sentence_index, sentence_text, processed_float32_audio)`` incrementally."""
        sentences = split_text_sentences(text, split_sentence=split_sentence)
        if not sentences:
            raise ValueError("Input text is empty or contains no synthesizable content.")

        vk = voice_key.lower()

        with self.lock:
            gsv_model = model_manager.get(vk)
            if gsv_model is None:
                raise KeyError(
                    f"Voice model '{vk}' is not loaded. Load it first via POST /v1/voices or /load_predefined_character."
                )

            source_sr = int(getattr(gsv_model, "SAMPLE_RATE", NATIVE_SAMPLE_RATE) or NATIVE_SAMPLE_RATE)
            effective_target_sr = int(target_sample_rate) if target_sample_rate is not None else source_sr
            pause_samples = (
                make_silence(pause_ms, effective_target_sr) if pause_ms > 0 else None
            )

            prompt_audio = ReferenceAudio(
                prompt_wav=ref_config["audio_path"],
                prompt_text=ref_config["audio_text"],
                language=ref_config["language"],
            )
            context.current_speaker = vk
            context.current_prompt_audio = prompt_audio

            total = len(sentences)
            for idx, sentence in enumerate(sentences):
                if cancel_event is not None and cancel_event.is_set():
                    break
                tts_client.stop_event.clear()
                tts_kwargs: Dict[str, Any] = {
                    "text": sentence,
                    "prompt_audio": prompt_audio,
                    "encoder": gsv_model.T2S_ENCODER,
                    "first_stage_decoder": gsv_model.T2S_FIRST_STAGE_DECODER,
                    "stage_decoder": gsv_model.T2S_STAGE_DECODER,
                    "vocoder": gsv_model.VITS,
                    "prompt_encoder": gsv_model.PROMPT_ENCODER,
                    "language": gsv_model.LANGUAGE,
                }
                if getattr(gsv_model, "CFM_DIT", None) is not None:
                    tts_kwargs["gsv_model"] = gsv_model
                    if sample_steps is not None:
                        tts_kwargs["sample_steps"] = sample_steps
                    if cfg_rate is not None:
                        tts_kwargs["cfg_rate"] = cfg_rate
                raw_chunk = tts_client.tts(**tts_kwargs)
                if raw_chunk is None:
                    continue
                processed = postprocess_audio(
                    raw_chunk,
                    speed=speed,
                    source_sample_rate=source_sr,
                    target_sample_rate=effective_target_sr,
                    normalize=normalize,
                )
                if processed.size == 0:
                    continue
                if pause_samples is not None and pause_samples.size > 0 and idx < total - 1:
                    processed = np.concatenate([processed, pause_samples], axis=0)

                if on_sentence_done is not None:
                    on_sentence_done(
                        idx + 1,
                        total,
                        sentence,
                        audio_duration_ms(processed.size, effective_target_sr),
                    )

                yield idx, sentence, processed

    def synthesize(
        self,
        *,
        voice_key: str,
        text: str,
        ref_config: Dict[str, str],
        response_format: str = "wav",
        sample_rate: Optional[int] = None,
        split_sentence: bool = True,
        speed: float = 1.0,
        normalize: bool = False,
        pause_ms: int = 0,
        sample_steps: Optional[int] = None,
        cfg_rate: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        on_sentence_done: Optional[Callable[[int, int, str, int], None]] = None,
    ) -> SynthesisResult:
        """Synthesize full audio in memory and return encoded bytes + timing telemetry."""
        fmt = normalize_output_format(response_format)
        native_sr = model_manager.get_character_sample_rate(voice_key.lower())
        target_sr = resolve_sample_rate(fmt, sample_rate, native_sample_rate=native_sr)

        self.metrics.record_start()
        t0 = time.perf_counter()
        chunks: List[np.ndarray] = []
        try:
            for _idx, _sent, chunk in self.iter_sentence_audio(
                voice_key=voice_key,
                text=text,
                ref_config=ref_config,
                split_sentence=split_sentence,
                speed=speed,
                target_sample_rate=target_sr,
                normalize=normalize,
                pause_ms=pause_ms,
                sample_steps=sample_steps,
                cfg_rate=cfg_rate,
                cancel_event=cancel_event,
                on_sentence_done=on_sentence_done,
            ):
                chunks.append(chunk)

            if not chunks:
                raise RuntimeError("TTS synthesis produced no audio frames.")

            full_audio = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
            encoded = encode_audio(full_audio, fmt=fmt, sample_rate=target_sr)
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
            dur_ms = audio_duration_ms(full_audio.size, target_sr)
            rtf = round(elapsed_ms / dur_ms, 4) if dur_ms > 0 else 0.0

            self.metrics.record_success(duration_ms=dur_ms, synthesis_time_ms=elapsed_ms)
            return SynthesisResult(
                audio_bytes=encoded,
                audio_float=full_audio,
                response_format=fmt,
                sample_rate=target_sr,
                duration_ms=dur_ms,
                synthesis_time_ms=elapsed_ms,
                rtf=rtf,
                sentences=len(chunks),
            )
        except Exception:
            self.metrics.record_failure()
            raise
