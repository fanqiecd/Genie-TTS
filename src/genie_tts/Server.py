from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from email.parser import BytesParser
from email.policy import default as email_default_policy
import hmac
import logging
import os
import threading
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import Internal
from .API.AudioCodec import (
    CHANNELS,
    FORMAT_EXTENSIONS,
    FORMAT_MIME_TYPES,
    MAX_SAMPLE_RATE,
    MAX_SPEED,
    MIN_SAMPLE_RATE,
    MIN_SPEED,
    NATIVE_SAMPLE_RATE,
    STREAMABLE_CHUNK_FORMATS,
    SUPPORTED_OUTPUT_FORMATS,
    audio_duration_ms,
    encode_audio,
    encode_stream_chunk,
    make_silence,
    normalize_output_format,
    resolve_sample_rate,
)
from .API.GatewayRouter import build_gateway_router, get_client_ip
from .API.GatewayStore import gateway_store
from .API.Playground import PLAYGROUND_HTML
from .API.SynthesisEngine import SynthesisEngine
from .API.TaskManager import TaskManager
from .API.VoiceRegistry import VALID_LANGUAGES, voice_registry
from .Audio.ReferenceAudio import ReferenceAudio
from .Core.ModelOptimizer import (
    detect_physical_cores,
    get_cfm_precision,
    get_idle_unload_seconds,
    get_memory_profile,
    get_process_memory_mb,
    get_t2s_precision,
    should_fold_vits_weight_norm,
    should_release_aux_models,
    should_use_cpu_mem_arena,
    trim_process_memory,
)
from .Core.TTSPlayer import tts_player
from .ModelManager import model_manager
from .Utils.Language import normalize_language
from .Utils.Shared import context
from .Utils.TextSplitter import TextSplitter

logger = logging.getLogger(__name__)

API_VERSION = "2.1.0"

# 复用 Internal 层的统一状态，避免重复维护两份伴生字典导致卸载泄漏与状态不同步。
_reference_audios = Internal._reference_audios
SUPPORTED_AUDIO_EXTS = Internal.SUPPORTED_AUDIO_EXTS
_tts_lock = threading.Lock()

synthesis_engine = SynthesisEngine(lock=_tts_lock)
task_manager = TaskManager(engine=synthesis_engine)

_WS_SENTENCE_END_CHARS = frozenset({"。", "！", "？", "…", "!", "?", ".", "\n"})
_WS_SPLITTER = TextSplitter()


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def _get_configured_api_keys() -> List[str]:
    keys: List[str] = []
    single = os.getenv("GENIE_API_KEY", "").strip()
    if single:
        keys.append(single)
    multi = os.getenv("GENIE_API_KEYS", "").strip()
    if multi:
        keys.extend(k.strip() for k in multi.split(",") if k.strip())
    return keys


def _is_api_auth_enabled() -> bool:
    return bool(_get_configured_api_keys()) or gateway_store.has_any_keys()


def _authenticate_api_key(candidate: Optional[str]) -> Optional[Dict[str, Any]]:
    if not candidate:
        return None
    for idx, valid in enumerate(_get_configured_api_keys()):
        if hmac.compare_digest(candidate, valid):
            return {
                "id": f"env_{idx + 1}",
                "name": f"GENIE_API_KEY #{idx + 1}",
                "rpm_limit": 0,
                "source": "env",
            }
    return gateway_store.verify_db_key(candidate)


def _is_valid_api_key(candidate: Optional[str]) -> bool:
    if not _is_api_auth_enabled():
        return True
    return _authenticate_api_key(candidate) is not None


def _extract_request_api_key(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    query_key = request.query_params.get("api_key")
    if query_key:
        return query_key.strip()
    return None


def _extract_ws_api_key(websocket: WebSocket) -> Optional[str]:
    auth = websocket.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    header_key = websocket.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    query_key = websocket.query_params.get("api_key")
    if query_key:
        return query_key.strip()
    return None


def verify_api_key(request: Request) -> None:
    """FastAPI dependency enforcing GENIE_API_KEY / GENIE_API_KEYS or SQLite gateway API keys."""
    if not _is_api_auth_enabled():
        request.state.api_key_info = None
        return
    token = _extract_request_api_key(request)
    key_info = _authenticate_api_key(token)
    if key_info is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
        )
    rpm = int(key_info.get("rpm_limit") or 0)
    if rpm > 0:
        allowed, retry_after = gateway_store.check_rate_limit(f"key:{key_info['id']}", rpm)
        if not allowed:
            gateway_store.record_request(
                source="api",
                endpoint=request.url.path,
                status_code=429,
                key_id=key_info["id"],
                key_name=key_info["name"],
                client_ip=get_client_ip(request),
                error_message="API key rate limit exceeded",
            )
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({rpm} req/min). Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
    request.state.api_key_info = key_info


def _get_max_text_length(is_async_task: bool = False) -> int:
    env_name = "GENIE_MAX_TASK_TEXT_LENGTH" if is_async_task else "GENIE_MAX_TEXT_LENGTH"
    default_val = "100000" if is_async_task else "10000"
    try:
        return max(100, int(os.getenv(env_name, default_val)))
    except ValueError:
        return int(default_val)


def _get_cors_origins() -> List[str]:
    raw = os.getenv("GENIE_CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# ---------------------------------------------------------------------------
# FastAPI application & middleware
# ---------------------------------------------------------------------------

def _preload_characters_from_env(skip_loaded: bool = False) -> None:
    raw = os.getenv("GENIE_PRELOAD_CHARACTERS", "").strip()
    if not raw:
        return
    for item in raw.split(","):
        name = item.strip()
        if not name:
            continue
        canonical = Internal.CHARA_ALIAS_MAP.get(name.lower(), name.lower())
        if skip_loaded and canonical in model_manager.character_model_paths:
            continue
        logger.info("Preloading predefined character from GENIE_PRELOAD_CHARACTERS: %s", name)
        Internal.load_predefined_character(name)
        tts_dir = model_manager.character_model_paths.get(canonical, "")
        if tts_dir:
            voice_registry.register_predefined_presets(canonical, os.path.dirname(os.path.normpath(tts_dir)))
        voice_registry.sync_from_internal(canonical)


_idle_reaper_stop = threading.Event()
_idle_reaper_thread: Optional[threading.Thread] = None


def _idle_reaper_loop() -> None:
    while not _idle_reaper_stop.is_set():
        idle_secs = get_idle_unload_seconds()
        if idle_secs <= 0:
            break
        wait_interval = min(30.0, max(1.0, idle_secs / 2.0))
        if _idle_reaper_stop.wait(timeout=wait_interval):
            break
        if _tts_lock.acquire(blocking=False):
            try:
                model_manager.evict_idle_models(idle_secs)
                task_manager.trim_completed()
            except Exception as exc:
                logger.warning("Idle memory reaper tick failed: %s", exc)
            finally:
                _tts_lock.release()


def _start_idle_reaper() -> None:
    global _idle_reaper_thread
    if get_idle_unload_seconds() <= 0:
        return
    if _idle_reaper_thread is not None and _idle_reaper_thread.is_alive():
        return
    _idle_reaper_stop.clear()
    _idle_reaper_thread = threading.Thread(
        target=_idle_reaper_loop,
        name="genie-tts-idle-reaper",
        daemon=True,
    )
    _idle_reaper_thread.start()


def _stop_idle_reaper() -> None:
    global _idle_reaper_thread
    _idle_reaper_stop.set()
    if _idle_reaper_thread is not None and _idle_reaper_thread.is_alive():
        _idle_reaper_thread.join(timeout=2.0)
    _idle_reaper_thread = None


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _preload_characters_from_env(skip_loaded=True)
    _start_idle_reaper()
    try:
        yield
    finally:
        _stop_idle_reaper()


OPENAPI_TAGS = [
    {"name": "Web Gateway", "description": "Built-in self-hosted TTS Web Gateway APIs (auth, model catalog, API keys, logs)."},
    {"name": "OpenAI Compatible", "description": "Drop-in OpenAI TTS endpoints (`/v1/audio/speech`, `/v1/models`)."},
    {"name": "Speech Synthesis", "description": "Sync, streaming, GET, batch, and WebSocket TTS APIs."},
    {"name": "Voices & References", "description": "Voice lifecycle management and zero-shot / multi-emotion reference audio presets."},
    {"name": "Async Tasks", "description": "Asynchronous long-text synthesis job queue and audio download."},
    {"name": "Model Conversion", "description": "Zero-PyTorch GPT-SoVITS (v2/v2Pro/v2ProPlus/v4/v5dev/v5turbo) to Genie ONNX conversion & HuggingFace import."},
    {"name": "Health & System", "description": "Health probes, CPU optimization diagnostics, and runtime RTF metrics."},
    {"name": "Legacy API", "description": "Original Genie-TTS endpoints preserved for 100% backward compatibility."},
]

app = FastAPI(
    title="Genie-TTS API",
    description=(
        "Commercial-grade CPU Text-to-Speech API powered by Genie-TTS (GPT-SoVITS ONNX). "
        "Supports OpenAI-compatible `/v1/audio/speech`, multi-format encoding (`mp3`, `wav`, `opus`, `ogg`, `flac`, `pcm`), "
        "streaming HTTP & WebSocket synthesis, multi-emotion reference presets, batch dialogue synthesis, and async jobs."
    ),
    version=API_VERSION,
    openapi_tags=OPENAPI_TAGS,
    lifespan=_lifespan,
)

_cors_origins = _get_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Request-Id",
        "X-Process-Time-Ms",
        "X-Audio-Format",
        "X-Audio-Sample-Rate",
        "X-Audio-Channels",
        "X-Audio-Duration-Ms",
        "X-Synthesis-Time-Ms",
        "X-RTF",
        "X-Voice-Id",
        "X-Reference-Id",
    ],
)


@app.middleware("http")
async def _request_context_middleware(request: Request, call_next):
    req_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:16]}"
    request.state.request_id = req_id
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    response.headers.setdefault("X-Request-Id", req_id)
    response.headers.setdefault("X-Process-Time-Ms", str(elapsed_ms))
    return response


def _error_type_for_status(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code in (400, 422):
        return "invalid_request_error"
    if status_code == 413:
        return "payload_too_large"
    return "server_error"


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException):
    req_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:16]}")
    message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    resp_headers = dict(exc.headers or {})
    resp_headers.setdefault("X-Request-Id", req_id)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "error": {
                "message": message,
                "type": _error_type_for_status(exc.status_code),
                "code": exc.status_code,
                "request_id": req_id,
            },
        },
        headers=resp_headers,
    )


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class CharacterPayload(BaseModel):
    character_name: str
    onnx_model_dir: str
    language: str


class UnloadCharacterPayload(BaseModel):
    character_name: str


class PredefinedCharacterPayload(BaseModel):
    character_name: str


class ReferenceAudioPayload(BaseModel):
    character_name: str
    audio_path: str
    audio_text: str
    language: Optional[str] = None


class TTSPayload(BaseModel):
    character_name: str
    text: str
    split_sentence: bool = False
    save_path: Optional[str] = None
    reference_audio_path: Optional[str] = None
    reference_audio_text: Optional[str] = None
    reference_audio_language: Optional[str] = None
    response_format: Optional[str] = None
    sample_rate: Optional[int] = Field(default=None, ge=MIN_SAMPLE_RATE, le=MAX_SAMPLE_RATE)
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED)


class OpenAISpeechRequest(BaseModel):
    model: str = Field(default="genie-tts", description="Model ID (`genie-tts`, `tts-1`, `tts-1-hd`, or a voice ID).")
    input: str = Field(..., min_length=1, description="Text to synthesize into speech.")
    voice: str = Field(..., min_length=1, description="Voice ID, alias, or `voice:reference_id` shorthand.")
    response_format: str = Field(
        default="mp3",
        description="Output audio format: `mp3`, `wav`, `opus`, `ogg`, `flac`, or `pcm`.",
    )
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED, description="Playback speed multiplier (0.25–4.0).")
    # Genie-TTS vendor extensions (safely ignored by standard OpenAI clients)
    stream: bool = Field(default=False, description="Stream audio chunks incrementally as sentences complete.")
    sample_rate: Optional[int] = Field(
        default=None,
        ge=MIN_SAMPLE_RATE,
        le=MAX_SAMPLE_RATE,
        description="Target output sample rate in Hz (default 32000; 24000 for Opus).",
    )
    split_sentence: bool = Field(default=True, description="Automatically split long text into sentences.")
    normalize: bool = Field(default=False, description="Apply safe peak loudness normalization.")
    pause_ms: int = Field(default=0, ge=0, le=2000, description="Silence gap inserted between split sentences (ms).")
    reference_id: Optional[str] = Field(default=None, description="Named reference preset / emotion ID.")
    reference_audio_path: Optional[str] = Field(default=None, description="Per-request server-side reference audio path.")
    reference_audio_base64: Optional[str] = Field(default=None, description="Per-request base64 reference audio.")
    reference_audio_format: Optional[str] = Field(default=None, description="Format hint for base64 reference audio.")
    reference_audio_text: Optional[str] = Field(default=None, description="Transcript for per-request reference audio.")
    reference_audio_language: Optional[str] = Field(default=None, description="Language for per-request reference audio.")
    auto_load: Optional[bool] = Field(
        default=None,
        description="Auto-load predefined voice if not yet loaded (overrides GENIE_AUTO_LOAD_PREDEFINED).",
    )
    sample_steps: Optional[int] = Field(
        default=None,
        ge=1,
        le=64,
        description="Optional CFM ODE sampling steps for V4/V5 models (defaults: v4=8, v5turbo=4, v5dev=32).",
    )
    cfg_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="Optional Classifier-Free Guidance rate for V4/V5 models (defaults: v4/v5turbo=0.0, v5dev=1.30).",
    )


class VendorTTSRequest(BaseModel):
    voice: str = Field(..., min_length=1, description="Voice ID, alias, or `voice:reference_id` shorthand.")
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    response_format: str = Field(default="wav", description="Output format: `wav`, `mp3`, `opus`, `ogg`, `flac`, `pcm`.")
    return_type: Literal["binary", "json"] = Field(
        default="binary",
        description="`binary` returns raw audio bytes; `json` returns base64 audio + metadata.",
    )
    stream: bool = Field(default=False, description="Enable chunked streaming response (binary mode only).")
    sample_rate: Optional[int] = Field(default=None, ge=MIN_SAMPLE_RATE, le=MAX_SAMPLE_RATE)
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED)
    split_sentence: bool = Field(default=True)
    normalize: bool = Field(default=False)
    pause_ms: int = Field(default=0, ge=0, le=2000)
    save_path: Optional[str] = Field(default=None, description="Optional server path to also persist output audio.")
    reference_id: Optional[str] = None
    reference_audio_path: Optional[str] = None
    reference_audio_base64: Optional[str] = None
    reference_audio_format: Optional[str] = None
    reference_audio_text: Optional[str] = None
    reference_audio_language: Optional[str] = None
    auto_load: Optional[bool] = None
    sample_steps: Optional[int] = Field(default=None, ge=1, le=64)
    cfg_rate: Optional[float] = Field(default=None, ge=0.0, le=5.0)


class BatchTTSItem(BaseModel):
    text: str = Field(..., min_length=1)
    voice: Optional[str] = Field(default=None, description="Override default voice for this segment.")
    reference_id: Optional[str] = None
    speed: Optional[float] = Field(default=None, ge=MIN_SPEED, le=MAX_SPEED)
    pause_after_ms: int = Field(default=250, ge=0, le=5000, description="Silence appended after segment when merging.")
    split_sentence: Optional[bool] = None


class BatchTTSRequest(BaseModel):
    items: List[BatchTTSItem] = Field(..., min_length=1, max_length=100)
    default_voice: Optional[str] = Field(default=None, description="Fallback voice when an item omits `voice`.")
    response_format: str = Field(default="wav")
    sample_rate: Optional[int] = Field(default=None, ge=MIN_SAMPLE_RATE, le=MAX_SAMPLE_RATE)
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED)
    split_sentence: bool = Field(default=True)
    normalize: bool = Field(default=False)
    merge: bool = Field(default=False, description="Merge all segments into one continuous audio track.")
    return_type: Literal["binary", "json"] = Field(
        default="json",
        description="For `merge=true`, supports `binary` or `json` (with per-segment timestamps).",
    )
    auto_load: Optional[bool] = None


class AsyncTTSTaskRequest(BaseModel):
    voice: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    response_format: str = Field(default="wav")
    sample_rate: Optional[int] = Field(default=None, ge=MIN_SAMPLE_RATE, le=MAX_SAMPLE_RATE)
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED)
    split_sentence: bool = Field(default=True)
    normalize: bool = Field(default=False)
    pause_ms: int = Field(default=0, ge=0, le=2000)
    reference_id: Optional[str] = None
    reference_audio_path: Optional[str] = None
    reference_audio_base64: Optional[str] = None
    reference_audio_format: Optional[str] = None
    reference_audio_text: Optional[str] = None
    reference_audio_language: Optional[str] = None
    auto_load: Optional[bool] = None
    sample_steps: Optional[int] = Field(default=None, ge=1, le=64)
    cfg_rate: Optional[float] = Field(default=None, ge=0.0, le=5.0)


class LoadVoiceRequest(BaseModel):
    voice_id: str = Field(..., min_length=1, description="Voice ID or predefined character alias.")
    predefined: bool = Field(default=False, description="Load as a built-in predefined character (downloads if needed).")
    onnx_model_dir: Optional[str] = Field(default=None, description="Local ONNX model directory for custom voices.")
    language: Optional[str] = Field(default=None, description="Language for custom voice (`zh`, `en`, `jp`, `kr`, `hybrid`).")
    reference_audio_path: Optional[str] = None
    reference_audio_base64: Optional[str] = None
    reference_audio_format: Optional[str] = None
    reference_audio_text: Optional[str] = None
    reference_audio_language: Optional[str] = None
    reference_id: str = Field(default="default")


class RegisterReferenceRequest(BaseModel):
    reference_id: str = Field(default="default", min_length=1, description="Preset/emotion name (e.g. `default`, `happy`).")
    audio_text: str = Field(..., min_length=1, description="Exact transcript of the reference audio.")
    audio_path: Optional[str] = Field(default=None, description="Server-side audio path.")
    audio_base64: Optional[str] = Field(default=None, description="Base64 or data-URI encoded reference audio.")
    audio_format: Optional[str] = Field(default=None, description="Format hint for base64 audio (`wav`, `mp3`, etc.).")
    language: Optional[str] = Field(default=None, description="Reference audio language (defaults to voice language).")
    set_as_default: bool = Field(default=True, description="Make this preset the default reference for the voice.")


# ---------------------------------------------------------------------------
# Internal helpers for synthesis & multipart fallback
# ---------------------------------------------------------------------------

def _validate_text_input(text: str, is_async_task: bool = False) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    max_len = _get_max_text_length(is_async_task=is_async_task)
    if len(cleaned) > max_len:
        raise HTTPException(
            status_code=413,
            detail=f"Input text length ({len(cleaned)}) exceeds maximum allowed length ({max_len}).",
        )
    return cleaned


def _resolve_voice_and_reference(
    *,
    voice: str,
    reference_id: Optional[str] = None,
    reference_audio_path: Optional[str] = None,
    reference_audio_base64: Optional[str] = None,
    reference_audio_format: Optional[str] = None,
    reference_audio_text: Optional[str] = None,
    reference_audio_language: Optional[str] = None,
    auto_load: Optional[bool] = None,
    require_model_loaded: bool = True,
) -> Tuple[str, Dict[str, str], str]:
    raw_voice, parsed_ref_id = voice_registry.parse_voice_spec(voice, reference_id)
    try:
        voice_key = voice_registry.resolve_voice_key(
            raw_voice,
            allow_openai_fallback=True,
            auto_load_predefined=auto_load,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if require_model_loaded and model_manager.get(voice_key) is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Voice '{voice_key}' is not loaded. Load it first via POST /v1/voices "
                f"(or set auto_load=true / GENIE_AUTO_LOAD_PREDEFINED=1 for predefined voices)."
            ),
        )

    try:
        ref_config, effective_ref_id = voice_registry.resolve_reference_config(
            voice_key,
            reference_id=parsed_ref_id,
            reference_audio_path=reference_audio_path,
            reference_audio_base64=reference_audio_base64,
            reference_audio_format=reference_audio_format,
            reference_audio_text=reference_audio_text,
            reference_audio_language=reference_audio_language,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return voice_key, ref_config, effective_ref_id


def _build_audio_headers(
    *,
    fmt: str,
    sample_rate: int,
    voice_key: str,
    reference_id: str,
    duration_ms: Optional[int] = None,
    synthesis_time_ms: Optional[int] = None,
    rtf: Optional[float] = None,
) -> Dict[str, str]:
    ext = FORMAT_EXTENSIONS.get(fmt, fmt)
    headers = {
        "Content-Disposition": f'inline; filename="speech.{ext}"',
        "X-Audio-Format": fmt,
        "X-Audio-Sample-Rate": str(sample_rate),
        "X-Audio-Channels": str(CHANNELS),
        "X-Voice-Id": voice_key,
        "X-Reference-Id": reference_id,
    }
    if duration_ms is not None:
        headers["X-Audio-Duration-Ms"] = str(duration_ms)
    if synthesis_time_ms is not None:
        headers["X-Synthesis-Time-Ms"] = str(synthesis_time_ms)
    if rtf is not None:
        headers["X-RTF"] = f"{rtf:.4f}"
    return headers


def _save_bytes_if_requested(save_path: Optional[str], data: bytes) -> None:
    if not save_path:
        return
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(save_path, "wb") as fh:
        fh.write(data)


async def _execute_vendor_tts(
    *,
    request: Request,
    voice: str,
    text: str,
    response_format: str,
    return_type: str = "binary",
    stream: bool = False,
    sample_rate: Optional[int] = None,
    speed: float = 1.0,
    split_sentence: bool = True,
    normalize: bool = False,
    pause_ms: int = 0,
    save_path: Optional[str] = None,
    reference_id: Optional[str] = None,
    reference_audio_path: Optional[str] = None,
    reference_audio_base64: Optional[str] = None,
    reference_audio_format: Optional[str] = None,
    reference_audio_text: Optional[str] = None,
    reference_audio_language: Optional[str] = None,
    auto_load: Optional[bool] = None,
    sample_steps: Optional[int] = None,
    cfg_rate: Optional[float] = None,
) -> Response:
    req_t0 = time.perf_counter()
    key_info = getattr(request.state, "api_key_info", None)
    log_source = getattr(request.state, "gateway_source", None) or "api"
    client_ip = get_client_ip(request)
    endpoint_path = request.url.path

    def _log_tts_call(
        *,
        status_code: int,
        voice_id: Optional[str] = None,
        fmt_val: Optional[str] = None,
        sr_val: Optional[int] = None,
        chars: int = 0,
        audio_ms: int = 0,
        err: Optional[str] = None,
    ) -> None:
        latency_ms = max(1, int(round((time.perf_counter() - req_t0) * 1000.0)))
        gateway_store.record_request(
            source=log_source,
            endpoint=endpoint_path,
            status_code=status_code,
            key_id=key_info["id"] if isinstance(key_info, dict) else None,
            key_name=key_info["name"] if isinstance(key_info, dict) else None,
            client_ip=client_ip,
            voice_id=voice_id,
            response_format=fmt_val,
            sample_rate=sr_val,
            char_count=chars,
            audio_ms=audio_ms,
            latency_ms=latency_ms,
            error_message=err,
        )

    cleaned_text = _validate_text_input(text, is_async_task=False)
    try:
        fmt = normalize_output_format(response_format)
        if sample_rate is not None:
            resolve_sample_rate(fmt, sample_rate)
    except ValueError as exc:
        _log_tts_call(status_code=400, voice_id=voice, chars=len(cleaned_text), err=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        voice_key, ref_config, effective_ref_id = _resolve_voice_and_reference(
            voice=voice,
            reference_id=reference_id,
            reference_audio_path=reference_audio_path,
            reference_audio_base64=reference_audio_base64,
            reference_audio_format=reference_audio_format,
            reference_audio_text=reference_audio_text,
            reference_audio_language=reference_audio_language,
            auto_load=auto_load,
            require_model_loaded=True,
        )
    except HTTPException as exc:
        _log_tts_call(status_code=exc.status_code, voice_id=voice, fmt_val=fmt, chars=len(cleaned_text), err=str(exc.detail))
        raise

    try:
        native_sr = model_manager.get_character_sample_rate(voice_key)
        target_sr = resolve_sample_rate(fmt, sample_rate, native_sample_rate=native_sr)
    except ValueError as exc:
        _log_tts_call(status_code=400, voice_id=voice_key, fmt_val=fmt, chars=len(cleaned_text), err=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if stream and return_type == "binary":
        return await _stream_vendor_tts(
            voice_key=voice_key,
            reference_id=effective_ref_id,
            text=cleaned_text,
            ref_config=ref_config,
            fmt=fmt,
            target_sr=target_sr,
            speed=speed,
            split_sentence=split_sentence,
            normalize=normalize,
            pause_ms=pause_ms,
            save_path=save_path,
            sample_steps=sample_steps,
            cfg_rate=cfg_rate,
            on_complete=lambda ok, dur_ms, err_msg: _log_tts_call(
                status_code=200 if ok else 500,
                voice_id=voice_key,
                fmt_val=fmt,
                sr_val=target_sr,
                chars=len(cleaned_text),
                audio_ms=dur_ms,
                err=err_msg,
            ),
        )

    try:
        result = await asyncio.to_thread(
            synthesis_engine.synthesize,
            voice_key=voice_key,
            text=cleaned_text,
            ref_config=ref_config,
            response_format=fmt,
            sample_rate=target_sr,
            split_sentence=split_sentence,
            speed=speed,
            normalize=normalize,
            pause_ms=pause_ms,
            sample_steps=sample_steps,
            cfg_rate=cfg_rate,
        )
    except KeyError as exc:
        _log_tts_call(status_code=404, voice_id=voice_key, fmt_val=fmt, sr_val=target_sr, chars=len(cleaned_text), err=str(exc))
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        _log_tts_call(status_code=400, voice_id=voice_key, fmt_val=fmt, sr_val=target_sr, chars=len(cleaned_text), err=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        _log_tts_call(status_code=422, voice_id=voice_key, fmt_val=fmt, sr_val=target_sr, chars=len(cleaned_text), err=str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Synthesis failed: %s", exc, exc_info=True)
        _log_tts_call(status_code=500, voice_id=voice_key, fmt_val=fmt, sr_val=target_sr, chars=len(cleaned_text), err=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if save_path:
        _save_bytes_if_requested(save_path, result.audio_bytes)

    _log_tts_call(
        status_code=200,
        voice_id=voice_key,
        fmt_val=result.response_format,
        sr_val=result.sample_rate,
        chars=len(cleaned_text),
        audio_ms=result.duration_ms,
    )

    headers = _build_audio_headers(
        fmt=result.response_format,
        sample_rate=result.sample_rate,
        voice_key=voice_key,
        reference_id=effective_ref_id,
        duration_ms=result.duration_ms,
        synthesis_time_ms=result.synthesis_time_ms,
        rtf=result.rtf,
    )

    if return_type == "json":
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            content={
                "request_id": req_id,
                "voice_id": voice_key,
                "reference_id": effective_ref_id,
                "format": result.response_format,
                "mime_type": FORMAT_MIME_TYPES[result.response_format],
                "sample_rate": result.sample_rate,
                "channels": CHANNELS,
                "duration_ms": result.duration_ms,
                "synthesis_time_ms": result.synthesis_time_ms,
                "rtf": result.rtf,
                "sentences": result.sentences,
                "audio_size_bytes": len(result.audio_bytes),
                "audio_base64": base64.b64encode(result.audio_bytes).decode("ascii"),
            },
            headers={k: v for k, v in headers.items() if k != "Content-Disposition"},
        )

    return Response(
        content=result.audio_bytes,
        media_type=FORMAT_MIME_TYPES[result.response_format],
        headers=headers,
    )


async def _stream_vendor_tts(
    *,
    voice_key: str,
    reference_id: str,
    text: str,
    ref_config: Dict[str, str],
    fmt: str,
    target_sr: int,
    speed: float,
    split_sentence: bool,
    normalize: bool,
    pause_ms: int,
    save_path: Optional[str],
    sample_steps: Optional[int] = None,
    cfg_rate: Optional[float] = None,
    on_complete: Optional[Callable[[bool, int, Optional[str]], None]] = None,
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    chunk_queue: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()
    cancel_event = threading.Event()

    def _worker() -> None:
        synthesis_engine.metrics.record_start()
        t0 = time.perf_counter()
        total_samples = 0
        collected_float: List[np.ndarray] = []
        succeeded = False
        try:
            if fmt in STREAMABLE_CHUNK_FORMATS:
                is_first = True
                for _idx, _sent, audio_chunk in synthesis_engine.iter_sentence_audio(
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
                ):
                    total_samples += audio_chunk.size
                    if save_path:
                        collected_float.append(audio_chunk)
                    encoded = encode_stream_chunk(audio_chunk, fmt=fmt, sample_rate=target_sr, is_first=is_first)
                    is_first = False
                    if encoded:
                        loop.call_soon_threadsafe(chunk_queue.put_nowait, encoded)
            else:
                # Container formats (flac/ogg/opus) require global headers; encode cleanly then chunk-stream.
                for _idx, _sent, audio_chunk in synthesis_engine.iter_sentence_audio(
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
                ):
                    total_samples += audio_chunk.size
                    collected_float.append(audio_chunk)

                if collected_float:
                    full_audio = np.concatenate(collected_float, axis=0) if len(collected_float) > 1 else collected_float[0]
                    payload = encode_audio(full_audio, fmt=fmt, sample_rate=target_sr)
                    step = 32768
                    for offset in range(0, len(payload), step):
                        if cancel_event.is_set():
                            break
                        loop.call_soon_threadsafe(chunk_queue.put_nowait, payload[offset : offset + step])

            if save_path and collected_float:
                full_audio = np.concatenate(collected_float, axis=0) if len(collected_float) > 1 else collected_float[0]
                _save_bytes_if_requested(save_path, encode_audio(full_audio, fmt=fmt, sample_rate=target_sr))

            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
            dur_ms = audio_duration_ms(total_samples, target_sr)
            synthesis_engine.metrics.record_success(duration_ms=dur_ms, synthesis_time_ms=elapsed_ms)
            succeeded = True
            if on_complete is not None:
                on_complete(True, dur_ms, None)
        except Exception as exc:
            logger.error("Error in streaming TTS worker: %s", exc, exc_info=True)
            if on_complete is not None:
                on_complete(False, 0, str(exc))
        finally:
            if not succeeded:
                synthesis_engine.metrics.record_failure()
            loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

    loop.run_in_executor(None, _worker)

    async def _gen() -> AsyncIterator[bytes]:
        try:
            while True:
                item = await chunk_queue.get()
                if item is None:
                    break
                yield item
        finally:
            cancel_event.set()

    headers = _build_audio_headers(
        fmt=fmt,
        sample_rate=target_sr,
        voice_key=voice_key,
        reference_id=reference_id,
    )
    return StreamingResponse(
        _gen(),
        media_type=FORMAT_MIME_TYPES[fmt],
        headers=headers,
    )


async def _parse_multipart_upload(request: Request) -> Tuple[Dict[str, str], Optional[bytes], Optional[str]]:
    """Parse multipart/form-data via Starlette (python-multipart) with a stdlib fallback."""
    fields: Dict[str, str] = {}
    file_bytes: Optional[bytes] = None
    filename: Optional[str] = None

    try:
        form = await request.form()
        for key, value in form.multi_items():
            if hasattr(value, "read"):
                file_bytes = await value.read()
                filename = getattr(value, "filename", None)
            else:
                fields[key] = str(value)
        return fields, file_bytes, filename
    except (RuntimeError, AssertionError, ModuleNotFoundError):
        # Fallback when python-multipart is not installed in a minimal runtime.
        content_type = request.headers.get("content-type", "")
        if "multipart/form-data" not in content_type.lower():
            raise HTTPException(
                status_code=400,
                detail="Expected 'multipart/form-data' content-type for file upload.",
            )
        body = await request.body()
        raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
        msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
        if not msg.is_multipart():
            raise HTTPException(status_code=400, detail="Invalid multipart/form-data payload.")
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            part_filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if part_filename is not None or name in {"file", "audio", "audio_file"}:
                file_bytes = payload
                filename = part_filename
            else:
                fields[name] = payload.decode("utf-8", errors="replace")
        return fields, file_bytes, filename


# ---------------------------------------------------------------------------
# Built-in Web Playground & Health / System Endpoints
# ---------------------------------------------------------------------------

_WEBUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WebUI")
if os.path.isdir(_WEBUI_DIR):
    app.mount("/webui", StaticFiles(directory=_WEBUI_DIR), name="webui")


def _load_webui_index_html() -> str:
    index_path = os.path.join(_WEBUI_DIR, "index.html")
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            pass
    return PLAYGROUND_HTML


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/playground", response_class=HTMLResponse, include_in_schema=False)
def playground_endpoint():
    return HTMLResponse(
        content=_load_webui_index_html(),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/health", tags=["Health & System", "Legacy API"])
def health_endpoint():
    """Lightweight liveness probe (preserves exact legacy JSON schema)."""
    return {
        "status": "ok",
        "loaded_characters": sorted(model_manager.character_model_paths.keys()),
    }


class TrimMemoryRequest(BaseModel):
    evict_characters: bool = Field(
        default=False,
        description="Evict cached character ONNX sessions from RAM (they remain registered and reload transparently on next request).",
    )
    evict_shared: bool = Field(
        default=True,
        description="Evict auxiliary shared ONNX sessions (CN-HuBERT, Speaker Verification, RoBERTa).",
    )
    clear_reference_cache: bool = Field(
        default=False,
        description="Clear cached ReferenceAudio embeddings from RAM.",
    )
    clear_completed_tasks: bool = Field(
        default=False,
        description="Drop finished async task audio payloads from RAM.",
    )


@app.get("/v1/health", tags=["Health & System"])
@app.get("/v1/status", tags=["Health & System"], dependencies=[Depends(verify_api_key)])
def system_status_endpoint():
    """Detailed commercial-grade health, CPU optimization, memory telemetry, voice, and RTF diagnostics."""
    loaded_voices = sorted(model_manager.character_model_paths.keys())
    resident_voices = model_manager.loaded_session_characters()
    mem_stats = get_process_memory_mb()
    return {
        "status": "ok",
        "version": API_VERSION,
        "auth_enabled": _is_api_auth_enabled(),
        "loaded_voices": loaded_voices,
        "loaded_voices_count": len(loaded_voices),
        "predefined_voices": sorted(Internal.CHARA_LANG.keys()),
        "supported_formats": list(SUPPORTED_OUTPUT_FORMATS),
        "supported_languages": list(VALID_LANGUAGES),
        "native_sample_rate": NATIVE_SAMPLE_RATE,
        "cpu_optimization": {
            "physical_cores": detect_physical_cores(),
            "t2s_precision": get_t2s_precision(),
            "cfm_precision": get_cfm_precision(),
            "fold_vits_weight_norm": should_fold_vits_weight_norm(),
            "ort_intra_threads_override": os.getenv("GENIE_ORT_INTRA_THREADS") or None,
            "ort_t2s_stage_threads_override": os.getenv("GENIE_ORT_T2S_STAGE_THREADS") or None,
        },
        "memory": {
            "profile": get_memory_profile(),
            "rss_mb": mem_stats["rss_mb"],
            "peak_rss_mb": mem_stats["peak_rss_mb"],
            "cpu_mem_arena": should_use_cpu_mem_arena(),
            "release_aux_models": should_release_aux_models(),
            "idle_unload_seconds": get_idle_unload_seconds(),
            "resident_voices": resident_voices,
            "resident_voices_count": len(resident_voices),
            "task_audio_cache_mb": round(task_manager.stored_audio_bytes() / 1048576.0, 2),
        },
        "shared_models": {
            "cn_hubert_loaded": model_manager.cn_hubert is not None,
            "speaker_verification_loaded": model_manager.speaker_verification_model is not None,
            "roberta_loaded": model_manager.roberta_model is not None,
            "vocoders_loaded": sorted(model_manager.vocoders.keys()),
        },
        "metrics": synthesis_engine.metrics.snapshot(),
    }


@app.post("/v1/system/trim", tags=["Health & System"], dependencies=[Depends(verify_api_key)])
def trim_system_memory_endpoint(payload: Optional[TrimMemoryRequest] = None):
    """Trigger GC + OS heap trim and optionally evict cached ONNX sessions to minimize resident RAM."""
    req = payload or TrimMemoryRequest()
    before = get_process_memory_mb()["rss_mb"]
    with _tts_lock:
        evicted = model_manager.evict_cached_sessions(
            include_characters=req.evict_characters,
            include_shared=req.evict_shared,
        )
        if req.clear_reference_cache:
            ReferenceAudio.clear_cache()
        task_bytes_freed = task_manager.trim_completed(clear_all=req.clear_completed_tasks)
        os_trimmed = trim_process_memory()
    after = get_process_memory_mb()["rss_mb"]
    freed_mb = round(max(0.0, before - after), 1) if (before is not None and after is not None) else None
    return {
        "status": "ok",
        "memory_profile": get_memory_profile(),
        "rss_before_mb": before,
        "rss_after_mb": after,
        "freed_mb": freed_mb,
        "os_heap_trimmed": os_trimmed,
        "evicted_characters": evicted["evicted_characters"],
        "evicted_shared": evicted["evicted_shared"],
        "task_bytes_freed": task_bytes_freed,
        "resident_voices": model_manager.loaded_session_characters(),
    }


@app.get("/v1/metrics", tags=["Health & System"], dependencies=[Depends(verify_api_key)])
def metrics_endpoint():
    """Runtime TTS request counts, audio duration synthesized, and average RTF."""
    snap = synthesis_engine.metrics.snapshot()
    snap["memory"] = get_process_memory_mb()
    return snap


# ---------------------------------------------------------------------------
# OpenAI-Compatible Endpoints (/v1/models, /v1/audio/speech)
# ---------------------------------------------------------------------------

@app.get("/v1/models", tags=["OpenAI Compatible"], dependencies=[Depends(verify_api_key)])
def list_openai_models_endpoint():
    now = int(time.time())
    model_ids = ["genie-tts", "tts-1", "tts-1-hd"]
    for voice_id in sorted(model_manager.character_model_paths.keys()):
        if voice_id not in model_ids:
            model_ids.append(voice_id)
    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": now,
                "owned_by": "genie-tts",
            }
            for mid in model_ids
        ],
    }


@app.get("/v1/models/{model_id}", tags=["OpenAI Compatible"], dependencies=[Depends(verify_api_key)])
def get_openai_model_endpoint(model_id: str):
    known = {"genie-tts", "tts-1", "tts-1-hd"} | set(model_manager.character_model_paths.keys())
    if model_id not in known and model_id.lower() not in known:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    return {
        "id": model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "genie-tts",
    }


@app.post("/v1/audio/speech", tags=["OpenAI Compatible"], dependencies=[Depends(verify_api_key)])
async def openai_audio_speech_endpoint(payload: OpenAISpeechRequest, request: Request):
    """Drop-in OpenAI `/v1/audio/speech` compatible endpoint with Genie-TTS extensions."""
    return await _execute_vendor_tts(
        request=request,
        voice=payload.voice,
        text=payload.input,
        response_format=payload.response_format,
        return_type="binary",
        stream=payload.stream,
        sample_rate=payload.sample_rate,
        speed=payload.speed,
        split_sentence=payload.split_sentence,
        normalize=payload.normalize,
        pause_ms=payload.pause_ms,
        reference_id=payload.reference_id,
        reference_audio_path=payload.reference_audio_path,
        reference_audio_base64=payload.reference_audio_base64,
        reference_audio_format=payload.reference_audio_format,
        reference_audio_text=payload.reference_audio_text,
        reference_audio_language=payload.reference_audio_language,
        auto_load=payload.auto_load,
        sample_steps=payload.sample_steps,
        cfg_rate=payload.cfg_rate,
    )


# ---------------------------------------------------------------------------
# Vendor Speech Synthesis Endpoints (/v1/tts, GET /v1/tts, /v1/tts/batch, WS)
# ---------------------------------------------------------------------------

@app.post("/v1/tts", tags=["Speech Synthesis"], dependencies=[Depends(verify_api_key)])
async def vendor_tts_post_endpoint(payload: VendorTTSRequest, request: Request):
    """Full-featured TTS synthesis supporting binary, JSON+Base64, streaming, and zero-shot cloning."""
    return await _execute_vendor_tts(
        request=request,
        voice=payload.voice,
        text=payload.text,
        response_format=payload.response_format,
        return_type=payload.return_type,
        stream=payload.stream,
        sample_rate=payload.sample_rate,
        speed=payload.speed,
        split_sentence=payload.split_sentence,
        normalize=payload.normalize,
        pause_ms=payload.pause_ms,
        save_path=payload.save_path,
        reference_id=payload.reference_id,
        reference_audio_path=payload.reference_audio_path,
        reference_audio_base64=payload.reference_audio_base64,
        reference_audio_format=payload.reference_audio_format,
        reference_audio_text=payload.reference_audio_text,
        reference_audio_language=payload.reference_audio_language,
        auto_load=payload.auto_load,
        sample_steps=payload.sample_steps,
        cfg_rate=payload.cfg_rate,
    )


@app.get("/v1/tts", tags=["Speech Synthesis"], dependencies=[Depends(verify_api_key)])
async def vendor_tts_get_endpoint(
    request: Request,
    voice: str = Query(..., min_length=1, description="Voice ID, alias, or `voice:reference_id`."),
    text: str = Query(..., min_length=1, description="Text to synthesize."),
    format: str = Query(default="mp3", alias="format", description="Audio format: mp3, wav, opus, ogg, flac, pcm."),
    sample_rate: Optional[int] = Query(default=None, ge=MIN_SAMPLE_RATE, le=MAX_SAMPLE_RATE),
    speed: float = Query(default=1.0, ge=MIN_SPEED, le=MAX_SPEED),
    reference_id: Optional[str] = Query(default=None),
    split_sentence: bool = Query(default=True),
    stream: bool = Query(default=False),
    normalize: bool = Query(default=False),
    pause_ms: int = Query(default=0, ge=0, le=2000),
    auto_load: Optional[bool] = Query(default=None),
    sample_steps: Optional[int] = Query(default=None, ge=1, le=64),
    cfg_rate: Optional[float] = Query(default=None, ge=0.0, le=5.0),
):
    """URL-friendly GET synthesis endpoint (ideal for HTML `<audio src=...>` and quick testing)."""
    return await _execute_vendor_tts(
        request=request,
        voice=voice,
        text=text,
        response_format=format,
        return_type="binary",
        stream=stream,
        sample_rate=sample_rate,
        speed=speed,
        split_sentence=split_sentence,
        normalize=normalize,
        pause_ms=pause_ms,
        reference_id=reference_id,
        auto_load=auto_load,
        sample_steps=sample_steps,
        cfg_rate=cfg_rate,
    )


@app.post("/v1/tts/batch", tags=["Speech Synthesis"], dependencies=[Depends(verify_api_key)])
async def batch_tts_endpoint(payload: BatchTTSRequest, request: Request):
    """Synthesize multiple lines or multi-speaker dialogues, optionally merged with timestamps."""
    try:
        fmt = normalize_output_format(payload.response_format)
        if payload.sample_rate is not None:
            resolve_sample_rate(fmt, payload.sample_rate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resolved_items: List[Tuple[int, BatchTTSItem, str, Dict[str, str], str, str]] = []
    for idx, item in enumerate(payload.items):
        cleaned = _validate_text_input(item.text, is_async_task=False)
        raw_voice = item.voice or payload.default_voice
        if not raw_voice:
            raise HTTPException(
                status_code=400,
                detail=f"Item {idx} is missing 'voice' and no 'default_voice' was provided.",
            )
        vk, ref_cfg, ref_id = _resolve_voice_and_reference(
            voice=raw_voice,
            reference_id=item.reference_id,
            auto_load=payload.auto_load,
            require_model_loaded=True,
        )
        resolved_items.append((idx, item, cleaned, ref_cfg, vk, ref_id))

    native_sr = max(
        (model_manager.get_character_sample_rate(item_vk) for _, _, _, _, item_vk, _ in resolved_items),
        default=NATIVE_SAMPLE_RATE,
    )
    try:
        target_sr = resolve_sample_rate(fmt, payload.sample_rate, native_sample_rate=native_sr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _run_batch():
        t0 = time.perf_counter()
        results_meta: List[Dict[str, Any]] = []
        merged_segments: List[np.ndarray] = []
        cursor_ms = 0

        for idx, item, cleaned, ref_cfg, vk, ref_id in resolved_items:
            item_speed = item.speed if item.speed is not None else payload.speed
            item_split = item.split_sentence if item.split_sentence is not None else payload.split_sentence
            res = synthesis_engine.synthesize(
                voice_key=vk,
                text=cleaned,
                ref_config=ref_cfg,
                response_format="pcm" if payload.merge else fmt,
                sample_rate=target_sr,
                split_sentence=item_split,
                speed=item_speed,
                normalize=payload.normalize,
            )
            seg_info: Dict[str, Any] = {
                "index": idx,
                "voice_id": vk,
                "reference_id": ref_id,
                "text": cleaned,
                "duration_ms": res.duration_ms,
                "synthesis_time_ms": res.synthesis_time_ms,
                "rtf": res.rtf,
            }
            if payload.merge:
                seg_info["start_ms"] = cursor_ms
                seg_info["end_ms"] = cursor_ms + res.duration_ms
                merged_segments.append(res.audio_float)
                cursor_ms += res.duration_ms
                if item.pause_after_ms > 0 and idx < len(resolved_items) - 1:
                    gap = make_silence(item.pause_after_ms, target_sr)
                    if gap.size > 0:
                        merged_segments.append(gap)
                        cursor_ms += audio_duration_ms(gap.size, target_sr)
            else:
                seg_info["format"] = fmt
                seg_info["sample_rate"] = target_sr
                seg_info["audio_size_bytes"] = len(res.audio_bytes)
                seg_info["audio_base64"] = base64.b64encode(res.audio_bytes).decode("ascii")
            results_meta.append(seg_info)

        total_synth_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
        if payload.merge:
            full_audio = np.concatenate(merged_segments, axis=0) if len(merged_segments) > 1 else merged_segments[0]
            encoded = encode_audio(full_audio, fmt=fmt, sample_rate=target_sr)
            total_dur_ms = audio_duration_ms(full_audio.size, target_sr)
            return encoded, total_dur_ms, total_synth_ms, results_meta
        return None, sum(r["duration_ms"] for r in results_meta), total_synth_ms, results_meta

    try:
        merged_bytes, total_dur_ms, total_synth_ms, segments_meta = await asyncio.to_thread(_run_batch)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Batch TTS failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    total_rtf = round(total_synth_ms / total_dur_ms, 4) if total_dur_ms > 0 else 0.0
    req_id = getattr(request.state, "request_id", None)

    if payload.merge and payload.return_type == "binary":
        headers = _build_audio_headers(
            fmt=fmt,
            sample_rate=target_sr,
            voice_key=resolved_items[0][4],
            reference_id=resolved_items[0][5],
            duration_ms=total_dur_ms,
            synthesis_time_ms=total_synth_ms,
            rtf=total_rtf,
        )
        return Response(content=merged_bytes, media_type=FORMAT_MIME_TYPES[fmt], headers=headers)

    body: Dict[str, Any] = {
        "request_id": req_id,
        "format": fmt,
        "mime_type": FORMAT_MIME_TYPES[fmt],
        "sample_rate": target_sr,
        "channels": CHANNELS,
        "merged": payload.merge,
        "total_duration_ms": total_dur_ms,
        "total_synthesis_time_ms": total_synth_ms,
        "rtf": total_rtf,
        "items": segments_meta,
    }
    if payload.merge and merged_bytes is not None:
        body["audio_size_bytes"] = len(merged_bytes)
        body["audio_base64"] = base64.b64encode(merged_bytes).decode("ascii")
    return JSONResponse(content=body)


def _pop_complete_ws_sentences(buffer: str, min_effective_len: int = 5) -> Tuple[List[str], str]:
    """Split completed sentences out of a streaming LLM text buffer while retaining trailing fragment."""
    last_end = -1
    for i, ch in enumerate(buffer):
        if ch in _WS_SENTENCE_END_CHARS:
            prefix = buffer[: i + 1]
            if _WS_SPLITTER.get_effective_len(prefix) >= min_effective_len:
                last_end = i
    if last_end < 0:
        return [], buffer
    ready = buffer[: last_end + 1]
    remainder = buffer[last_end + 1 :]
    sentences = [s.strip() for s in _WS_SPLITTER.split(ready) if s and s.strip()]
    return sentences, remainder


@app.websocket("/v1/tts/ws")
async def websocket_tts_endpoint(websocket: WebSocket):
    """Bidirectional WebSocket TTS streaming endpoint for real-time LLM voice agents."""
    if _is_api_auth_enabled() and not _is_valid_api_key(_extract_ws_api_key(websocket)):
        await websocket.close(code=4401, reason="Unauthorized")
        return

    await websocket.accept()
    cancel_event = threading.Event()
    session_voice: Optional[str] = websocket.query_params.get("voice")
    session_ref_id: Optional[str] = websocket.query_params.get("reference_id")
    session_format: str = websocket.query_params.get("format", "pcm")
    sr_param = websocket.query_params.get("sample_rate")
    session_sr: Optional[int] = int(sr_param) if sr_param and sr_param.isdigit() else None
    speed_param = websocket.query_params.get("speed")
    session_speed: float = float(speed_param) if speed_param else 1.0
    session_normalize: bool = websocket.query_params.get("normalize", "0").lower() in {"1", "true", "yes"}

    text_buffer = ""
    sentence_counter = 0
    total_duration_ms = 0
    is_first_audio_chunk = True

    async def _synthesize_and_send(sentences: List[str]) -> None:
        nonlocal sentence_counter, total_duration_ms, is_first_audio_chunk
        if not sentences:
            return
        if not session_voice:
            await websocket.send_json({"type": "error", "message": "Voice is not configured. Send 'start' or pass ?voice=."})
            return

        fmt = normalize_output_format(session_format, default="pcm")
        vk, ref_cfg, _ = _resolve_voice_and_reference(
            voice=session_voice,
            reference_id=session_ref_id,
            require_model_loaded=True,
        )
        target_sr = resolve_sample_rate(
            fmt,
            session_sr,
            native_sample_rate=model_manager.get_character_sample_rate(vk),
        )

        for sentence in sentences:
            if cancel_event.is_set():
                return
            idx = sentence_counter
            sentence_counter += 1
            await websocket.send_json({"type": "sentence_start", "index": idx, "text": sentence})

            def _synth_one():
                synthesis_engine.metrics.record_start()
                t0 = time.perf_counter()
                try:
                    chunks = [
                        chunk
                        for _i, _s, chunk in synthesis_engine.iter_sentence_audio(
                            voice_key=vk,
                            text=sentence,
                            ref_config=ref_cfg,
                            split_sentence=False,
                            speed=session_speed,
                            target_sample_rate=target_sr,
                            normalize=session_normalize,
                            cancel_event=cancel_event,
                        )
                    ]
                    if not chunks:
                        synthesis_engine.metrics.record_success(0, 1)
                        return b"", 0
                    audio_arr = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
                    dur = audio_duration_ms(audio_arr.size, target_sr)
                    elapsed = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
                    data = encode_stream_chunk(
                        audio_arr,
                        fmt=fmt,
                        sample_rate=target_sr,
                        is_first=is_first_audio_chunk,
                    )
                    synthesis_engine.metrics.record_success(dur, elapsed)
                    return data, dur
                except Exception:
                    synthesis_engine.metrics.record_failure()
                    raise

            audio_bytes, dur_ms = await asyncio.to_thread(_synth_one)
            if audio_bytes:
                is_first_audio_chunk = False
                await websocket.send_bytes(audio_bytes)
            total_duration_ms += dur_ms
            await websocket.send_json({"type": "sentence_end", "index": idx, "duration_ms": dur_ms})

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = str(msg.get("type", "text")).lower()

            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "timestamp": time.time()})
                continue

            if msg_type == "start":
                session_voice = msg.get("voice") or session_voice
                session_ref_id = msg.get("reference_id", session_ref_id)
                session_format = msg.get("format") or msg.get("response_format") or session_format
                if msg.get("sample_rate") is not None:
                    session_sr = int(msg["sample_rate"])
                if msg.get("speed") is not None:
                    session_speed = float(msg["speed"])
                if msg.get("normalize") is not None:
                    session_normalize = bool(msg["normalize"])
                fmt = normalize_output_format(session_format, default="pcm")
                ws_native_sr = NATIVE_SAMPLE_RATE
                if session_voice:
                    try:
                        ws_vk = voice_registry.resolve_voice_key(
                            voice_registry.parse_voice_spec(session_voice, session_ref_id)[0],
                            auto_load_predefined=False,
                        )
                        ws_native_sr = model_manager.get_character_sample_rate(ws_vk)
                    except Exception:
                        ws_native_sr = NATIVE_SAMPLE_RATE
                sr = resolve_sample_rate(fmt, session_sr, native_sample_rate=ws_native_sr)
                await websocket.send_json(
                    {
                        "type": "started",
                        "voice": session_voice,
                        "format": fmt,
                        "sample_rate": sr,
                    }
                )
                continue

            if msg_type == "cancel":
                cancel_event.set()
                text_buffer = ""
                await websocket.send_json({"type": "cancelled"})
                break

            if msg_type == "text":
                delta = str(msg.get("text", ""))
                if delta:
                    text_buffer += delta
                ready_sentences, text_buffer = _pop_complete_ws_sentences(text_buffer)
                if ready_sentences:
                    await _synthesize_and_send(ready_sentences)
                if msg.get("flush") or msg.get("end"):
                    rem = text_buffer.strip()
                    text_buffer = ""
                    if rem:
                        await _synthesize_and_send([rem])
                if msg.get("end"):
                    await websocket.send_json(
                        {
                            "type": "done",
                            "sentences": sentence_counter,
                            "total_duration_ms": total_duration_ms,
                        }
                    )
                    break
                continue

            if msg_type == "flush":
                rem = text_buffer.strip()
                text_buffer = ""
                if rem:
                    await _synthesize_and_send([rem])
                await websocket.send_json({"type": "flushed", "sentences": sentence_counter})
                continue

            if msg_type == "end":
                rem = text_buffer.strip()
                text_buffer = ""
                if rem:
                    await _synthesize_and_send([rem])
                await websocket.send_json(
                    {
                        "type": "done",
                        "sentences": sentence_counter,
                        "total_duration_ms": total_duration_ms,
                    }
                )
                break

            await websocket.send_json({"type": "error", "message": f"Unknown message type '{msg_type}'."})
    except WebSocketDisconnect:
        cancel_event.set()
    except HTTPException as exc:
        try:
            await websocket.send_json({"type": "error", "code": exc.status_code, "message": str(exc.detail)})
            await websocket.close(code=1008)
        except Exception:
            pass
    except Exception as exc:
        logger.error("WebSocket TTS error: %s", exc, exc_info=True)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Voice & Reference Management Endpoints (/v1/voices, /references)
# ---------------------------------------------------------------------------

@app.get("/v1/voices", tags=["Voices & References"], dependencies=[Depends(verify_api_key)])
def list_voices_endpoint(
    loaded_only: bool = Query(default=False, description="Only return currently loaded voices."),
    language: Optional[str] = Query(default=None, description="Filter by language (`zh`, `en`, `jp`, `kr`, `hybrid`)."),
):
    voices = voice_registry.list_voices(loaded_only=loaded_only, language=language)
    return {
        "object": "list",
        "count": len(voices),
        "voices": voices,
    }


@app.get("/v1/voices/{voice_id}", tags=["Voices & References"], dependencies=[Depends(verify_api_key)])
def get_voice_endpoint(voice_id: str):
    info = voice_registry.get_voice_info(voice_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Voice '{voice_id}' not found.")
    return info


@app.post("/v1/voices", tags=["Voices & References"], dependencies=[Depends(verify_api_key)])
def load_voice_endpoint(payload: LoadVoiceRequest):
    """Unified endpoint to load a predefined or custom ONNX voice (optionally with reference audio)."""
    raw_id = payload.voice_id.strip()
    is_predefined_alias = raw_id.lower() in Internal.CHARA_ALIAS_MAP
    use_predefined = payload.predefined or (payload.onnx_model_dir is None and is_predefined_alias)

    try:
        if use_predefined:
            canonical = voice_registry.load_predefined_voice(raw_id)
            voice_key = canonical
        else:
            if not payload.onnx_model_dir or not payload.language:
                raise HTTPException(
                    status_code=400,
                    detail="For custom voices, both 'onnx_model_dir' and 'language' are required (or set 'predefined': true).",
                )
            Internal.load_character(
                character_name=raw_id,
                onnx_model_dir=payload.onnx_model_dir,
                language=payload.language,
            )
            voice_key = raw_id.lower()

        if payload.reference_audio_path or payload.reference_audio_base64:
            if not payload.reference_audio_text:
                raise HTTPException(
                    status_code=400,
                    detail="'reference_audio_text' is required when registering reference audio.",
                )
            voice_registry.register_reference(
                voice_id=voice_key,
                reference_id=payload.reference_id,
                audio_path=payload.reference_audio_path,
                audio_base64=payload.reference_audio_base64,
                audio_format=payload.reference_audio_format,
                audio_text=payload.reference_audio_text,
                language=payload.reference_audio_language,
                set_as_default=True,
            )
    except HTTPException:
        raise
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "status": "success",
        "voice": voice_registry.get_voice_info(voice_key),
    }


@app.delete("/v1/voices/{voice_id}", tags=["Voices & References"], dependencies=[Depends(verify_api_key)])
def unload_voice_endpoint(voice_id: str):
    vk = voice_registry.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
    try:
        Internal.unload_character(character_name=vk)
        voice_registry.on_voice_unloaded(vk)
        return {"status": "success", "voice_id": vk, "message": f"Voice '{vk}' unloaded."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v1/voices/{voice_id}/references", tags=["Voices & References"], dependencies=[Depends(verify_api_key)])
def list_voice_references_endpoint(voice_id: str):
    vk = voice_registry.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
    refs = voice_registry.list_references(vk)
    return {"voice_id": vk, "count": len(refs), "references": refs}


@app.post("/v1/voices/{voice_id}/references", tags=["Voices & References"], dependencies=[Depends(verify_api_key)])
def register_voice_reference_endpoint(voice_id: str, payload: RegisterReferenceRequest):
    """Register a named reference audio preset from server path or base64 payload."""
    try:
        preset = voice_registry.register_reference(
            voice_id=voice_id,
            reference_id=payload.reference_id,
            audio_path=payload.audio_path,
            audio_base64=payload.audio_base64,
            audio_format=payload.audio_format,
            audio_text=payload.audio_text,
            language=payload.language,
            set_as_default=payload.set_as_default,
        )
        return {
            "status": "success",
            "voice_id": voice_registry.resolve_voice_key(
                voice_id, allow_openai_fallback=False, auto_load_predefined=False
            ),
            "reference": preset.to_dict(is_default=payload.set_as_default),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post(
    "/v1/voices/{voice_id}/references/upload",
    tags=["Voices & References"],
    dependencies=[Depends(verify_api_key)],
)
async def upload_voice_reference_endpoint(voice_id: str, request: Request):
    """Upload a reference audio file via `multipart/form-data` (`file`, `audio_text`, optional `reference_id`, `language`)."""
    fields, file_bytes, filename = await _parse_multipart_upload(request)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Missing uploaded audio file ('file').")
    audio_text = fields.get("audio_text", "").strip()
    if not audio_text:
        raise HTTPException(status_code=400, detail="Missing required form field 'audio_text'.")

    reference_id = fields.get("reference_id", "default").strip() or "default"
    language = fields.get("language") or None
    set_as_default = fields.get("set_as_default", "true").strip().lower() not in {"0", "false", "no", "n"}

    try:
        preset = voice_registry.register_reference(
            voice_id=voice_id,
            reference_id=reference_id,
            audio_bytes=file_bytes,
            audio_format=filename,
            audio_text=audio_text,
            language=language,
            set_as_default=set_as_default,
        )
        vk = voice_registry.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        return {
            "status": "success",
            "voice_id": vk,
            "reference": preset.to_dict(is_default=set_as_default),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete(
    "/v1/voices/{voice_id}/references/{reference_id}",
    tags=["Voices & References"],
    dependencies=[Depends(verify_api_key)],
)
def delete_voice_reference_endpoint(voice_id: str, reference_id: str):
    deleted = voice_registry.delete_reference(voice_id, reference_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Reference preset '{reference_id}' not found for voice '{voice_id}'.",
        )
    return {"status": "success", "voice_id": voice_id.lower(), "reference_id": reference_id.lower()}


# ---------------------------------------------------------------------------
# Asynchronous Long-Text Synthesis Tasks (/v1/tasks/tts, /v1/tasks/{task_id})
# ---------------------------------------------------------------------------

@app.post(
    "/v1/tasks/tts",
    status_code=202,
    tags=["Async Tasks"],
    dependencies=[Depends(verify_api_key)],
)
def create_async_tts_task_endpoint(payload: AsyncTTSTaskRequest):
    """Submit a long-text synthesis job asynchronously; poll `/v1/tasks/{task_id}` for progress."""
    cleaned = _validate_text_input(payload.text, is_async_task=True)
    try:
        fmt = normalize_output_format(payload.response_format)
        if payload.sample_rate is not None:
            resolve_sample_rate(fmt, payload.sample_rate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    vk, ref_cfg, effective_ref_id = _resolve_voice_and_reference(
        voice=payload.voice,
        reference_id=payload.reference_id,
        reference_audio_path=payload.reference_audio_path,
        reference_audio_base64=payload.reference_audio_base64,
        reference_audio_format=payload.reference_audio_format,
        reference_audio_text=payload.reference_audio_text,
        reference_audio_language=payload.reference_audio_language,
        auto_load=payload.auto_load,
        require_model_loaded=True,
    )

    try:
        target_sr = resolve_sample_rate(
            fmt,
            payload.sample_rate,
            native_sample_rate=model_manager.get_character_sample_rate(vk),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task = task_manager.submit(
        voice_id=vk,
        reference_id=effective_ref_id,
        text=cleaned,
        ref_config=ref_cfg,
        response_format=fmt,
        sample_rate=target_sr,
        split_sentence=payload.split_sentence,
        speed=payload.speed,
        normalize=payload.normalize,
        pause_ms=payload.pause_ms,
        sample_steps=payload.sample_steps,
        cfg_rate=payload.cfg_rate,
    )
    return task.to_dict()


@app.get("/v1/tasks", tags=["Async Tasks"], dependencies=[Depends(verify_api_key)])
def list_async_tts_tasks_endpoint(limit: int = Query(default=50, ge=1, le=200)):
    tasks = task_manager.list_tasks(limit=limit)
    return {"object": "list", "count": len(tasks), "tasks": tasks}


@app.get("/v1/tasks/{task_id}", tags=["Async Tasks"], dependencies=[Depends(verify_api_key)])
def get_async_tts_task_endpoint(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return task.to_dict()


@app.get("/v1/tasks/{task_id}/audio", tags=["Async Tasks"], dependencies=[Depends(verify_api_key)])
def download_async_tts_task_audio_endpoint(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    if task.status != "completed" or task.audio_bytes is None:
        raise HTTPException(
            status_code=409,
            detail=f"Task '{task_id}' audio is not ready (current status: '{task.status}').",
        )
    headers = _build_audio_headers(
        fmt=task.response_format,
        sample_rate=task.effective_sample_rate,
        voice_key=task.voice_id,
        reference_id=task.reference_id,
        duration_ms=task.duration_ms,
        synthesis_time_ms=task.synthesis_time_ms,
        rtf=task.rtf,
    )
    ext = FORMAT_EXTENSIONS.get(task.response_format, task.response_format)
    headers["Content-Disposition"] = f'attachment; filename="{task.task_id}.{ext}"'
    return Response(
        content=task.audio_bytes,
        media_type=FORMAT_MIME_TYPES[task.response_format],
        headers=headers,
    )


@app.delete("/v1/tasks/{task_id}", tags=["Async Tasks"], dependencies=[Depends(verify_api_key)])
def cancel_or_delete_async_task_endpoint(task_id: str):
    outcome = task_manager.cancel_or_delete(task_id)
    if outcome is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return {"status": "success", "task_id": task_id, "action": outcome}


# ---------------------------------------------------------------------------
# Model Conversion Endpoints (/v1/convert, /v1/convert/inspect, /v1/convert/hf)
# ---------------------------------------------------------------------------

class InspectCheckpointRequest(BaseModel):
    pth_path: str = Field(..., min_length=1, description="Local SoVITS `.pth` or `.safetensors` path.")
    ckpt_path: Optional[str] = Field(default=None, description="Optional local GPT `.ckpt` or `.safetensors` path.")


class ConvertModelRequest(BaseModel):
    output_dir: str = Field(..., min_length=1, description="Target directory for converted Genie ONNX files.")
    ckpt_path: Optional[str] = Field(default=None, description="Local GPT `.ckpt` path (pair with `pth_path`).")
    pth_path: Optional[str] = Field(default=None, description="Local SoVITS `.pth` path (pair with `ckpt_path`).")
    source_dir: Optional[str] = Field(default=None, description="Local directory searched recursively for `.ckpt` + `.pth`.")
    hf_repo: Optional[str] = Field(
        default=None,
        description="HuggingFace repo ID or URL (e.g. `https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus`).",
    )
    ckpt_filter: Optional[str] = Field(default=None, description="Optional substring/glob filter for `.ckpt` (e.g. `e14`).")
    pth_filter: Optional[str] = Field(default=None, description="Optional substring/glob filter for `.pth` (e.g. `e8`).")
    revision: Optional[str] = Field(default=None, description="Optional HuggingFace branch/tag/commit revision.")
    token: Optional[str] = Field(default=None, description="Optional HuggingFace access token.")
    model_type: Literal["auto", "v2", "v2Pro", "v2ProPlus", "v4", "v5dev", "v5turbo"] = Field(default="auto")
    base_model_path: Optional[str] = Field(
        default=None,
        description="Optional local pretrained base SoVITS `.pth` for merging V4/V5 LoRA checkpoints offline.",
    )
    vocoder_pth_path: Optional[str] = Field(
        default=None,
        description="Optional local 48 kHz HiFi-GAN `vocoder.pth` to bundle with V4/V5 converted artifacts.",
    )
    verify: bool = Field(default=True, description="Validate generated ONNX files & external weight bounds.")
    verify_ort: bool = Field(default=False, description="Also load all generated ONNX models in ONNX Runtime.")
    verify_checksum: bool = Field(default=True, description="Verify SHA256SUMS for HuggingFace downloads if available.")
    load_as_voice: Optional[str] = Field(
        default=None,
        description="Optional voice ID to immediately load into the live server after conversion.",
    )
    language: Optional[str] = Field(
        default=None,
        description="Language (`zh`, `jp`, `en`, `kr`, `hybrid`) required when `load_as_voice` is set.",
    )


@app.get("/v1/convert/hf", tags=["Model Conversion"], dependencies=[Depends(verify_api_key)])
async def list_hf_checkpoints_endpoint(
    repo: str = Query(..., min_length=1, description="HuggingFace repo ID or URL."),
    revision: Optional[str] = Query(default=None),
    token: Optional[str] = Query(default=None),
):
    """List `.ckpt`/`.pth` files and candidate pairs in a HuggingFace repository without downloading weights."""
    try:
        return await asyncio.to_thread(
            Internal.list_hf_checkpoints,
            repo_id_or_url=repo,
            revision=revision,
            token=token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/convert/inspect", tags=["Model Conversion"], dependencies=[Depends(verify_api_key)])
async def inspect_checkpoint_endpoint(payload: InspectCheckpointRequest):
    """Inspect a local `.pth` (and optional `.ckpt`) architecture (`v2`/`v2Pro`/`v2ProPlus`/`v4`/`v5dev`/`v5turbo`) without PyTorch."""
    try:
        return await asyncio.to_thread(
            Internal.inspect_checkpoint,
            pth_path=payload.pth_path,
            ckpt_path=payload.ckpt_path,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/convert", tags=["Model Conversion"], dependencies=[Depends(verify_api_key)])
async def convert_model_endpoint(payload: ConvertModelRequest):
    """Convert GPT-SoVITS v2/v2Pro/v2ProPlus/v4/v5dev/v5turbo checkpoints to Genie ONNX."""
    if payload.load_as_voice and not payload.language:
        raise HTTPException(status_code=400, detail="'language' is required when 'load_as_voice' is specified.")

    def _run_convert() -> Dict[str, Any]:
        if payload.hf_repo:
            res = Internal.convert_from_huggingface(
                repo_id_or_url=payload.hf_repo,
                output_dir=payload.output_dir,
                ckpt_filter=payload.ckpt_filter,
                pth_filter=payload.pth_filter,
                revision=payload.revision,
                token=payload.token,
                model_type=payload.model_type,
                verify=payload.verify,
                verify_ort=payload.verify_ort,
                verify_checksum=payload.verify_checksum,
                base_model_path=payload.base_model_path,
                vocoder_pth_path=payload.vocoder_pth_path,
            )
        elif payload.source_dir:
            res = Internal.convert_directory(
                source_dir=payload.source_dir,
                output_dir=payload.output_dir,
                ckpt_filter=payload.ckpt_filter,
                pth_filter=payload.pth_filter,
                model_type=payload.model_type,
                verify=payload.verify,
                verify_ort=payload.verify_ort,
                base_model_path=payload.base_model_path,
                vocoder_pth_path=payload.vocoder_pth_path,
            )
        elif payload.ckpt_path and payload.pth_path:
            res = Internal.convert_to_onnx(
                torch_ckpt_path=payload.ckpt_path,
                torch_pth_path=payload.pth_path,
                output_dir=payload.output_dir,
                model_type=payload.model_type,
                verify=payload.verify,
                verify_ort=payload.verify_ort,
                base_model_path=payload.base_model_path,
                vocoder_pth_path=payload.vocoder_pth_path,
            )
        else:
            raise ValueError("Provide either 'hf_repo', 'source_dir', or both 'ckpt_path' and 'pth_path'.")

        if payload.load_as_voice:
            Internal.load_character(
                character_name=payload.load_as_voice,
                onnx_model_dir=res["output_dir"],
                language=payload.language or "zh",
            )
            res["loaded_voice"] = voice_registry.get_voice_info(payload.load_as_voice)
        return res

    try:
        return await asyncio.to_thread(_run_convert)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Model conversion failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Legacy Endpoints (100% Backward Compatible)
# ---------------------------------------------------------------------------

@app.post("/load_character", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
def load_character_endpoint(payload: CharacterPayload):
    try:
        Internal.load_character(
            character_name=payload.character_name,
            onnx_model_dir=payload.onnx_model_dir,
            language=payload.language,
        )
        return {"status": "success", "message": f"Character '{payload.character_name}' loaded."}
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/load_predefined_character", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
def load_predefined_character_endpoint(payload: PredefinedCharacterPayload):
    canonical = Internal.CHARA_ALIAS_MAP.get(payload.character_name.lower().strip())
    if canonical is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown predefined character '{payload.character_name}'. Available: {sorted(Internal.CHARA_LANG.keys())}",
        )
    try:
        Internal.load_predefined_character(character_name=payload.character_name)
        tts_dir = model_manager.character_model_paths.get(canonical, "")
        if tts_dir:
            voice_registry.register_predefined_presets(canonical, os.path.dirname(os.path.normpath(tts_dir)))
        voice_registry.sync_from_internal(canonical)
        return {
            "status": "success",
            "character_name": canonical,
            "message": f"Predefined character '{canonical}' loaded.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/unload_character", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
def unload_character_endpoint(payload: UnloadCharacterPayload):
    try:
        Internal.unload_character(character_name=payload.character_name)
        voice_registry.on_voice_unloaded(payload.character_name)
        return {"status": "success", "message": f"Character '{payload.character_name}' unloaded."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/set_reference_audio", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
def set_reference_audio_endpoint(payload: ReferenceAudioPayload):
    try:
        Internal.set_reference_audio(
            character_name=payload.character_name,
            audio_path=payload.audio_path,
            audio_text=payload.audio_text,
            language=payload.language,
        )
        voice_registry.sync_from_internal(payload.character_name)
        return {"status": "success", "message": f"Reference audio for '{payload.character_name}' set."}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def run_tts_in_background(
        character_name: str,
        text: str,
        split_sentence: bool,
        save_path: Optional[str],
        chunk_callback: Callable[[Optional[bytes]], None],
        ref_config: Optional[dict] = None,
):
    session_started = False
    try:
        with _tts_lock:
            character_key = character_name.lower()
            cfg = ref_config if ref_config is not None else _reference_audios[character_key]
            if save_path:
                parent_dir = os.path.dirname(save_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
            prompt_audio = ReferenceAudio(
                prompt_wav=cfg['audio_path'],
                prompt_text=cfg['audio_text'],
                language=cfg['language'],
            )
            context.current_speaker = character_key
            context.current_prompt_audio = prompt_audio
            tts_player.start_session(
                play=False,
                split=split_sentence,
                save_path=save_path,
                chunk_callback=chunk_callback,
                speaker=character_key,
                prompt_audio=prompt_audio,
            )
            session_started = True
            tts_player.feed(text)
            tts_player.end_session()
            tts_player.wait_for_tts_completion()
    except Exception as e:
        logger.error(f"Error in TTS background task: {e}", exc_info=True)
        if not session_started:
            chunk_callback(None)


async def audio_stream_generator(queue: asyncio.Queue) -> AsyncIterator[bytes]:
    while True:
        chunk = await queue.get()
        if chunk is None:
            break
        yield chunk


@app.post("/tts", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
async def tts_endpoint(payload: TTSPayload, request: Request):
    # If caller explicitly requests an encoded output format (wav/mp3/flac/ogg/opus/pcm),
    # delegate to the full vendor codec pipeline; otherwise preserve exact legacy raw-PCM stream.
    if payload.response_format is not None:
        return await _execute_vendor_tts(
            request=request,
            voice=payload.character_name,
            text=payload.text,
            response_format=payload.response_format,
            return_type="binary",
            stream=False,
            sample_rate=payload.sample_rate,
            speed=payload.speed,
            split_sentence=payload.split_sentence,
            save_path=payload.save_path,
            reference_audio_path=payload.reference_audio_path,
            reference_audio_text=payload.reference_audio_text,
            reference_audio_language=payload.reference_audio_language,
        )

    character_key = payload.character_name.lower()
    ref_config: Optional[dict] = None

    if payload.reference_audio_path is not None or payload.reference_audio_text is not None:
        if not payload.reference_audio_path or payload.reference_audio_text is None:
            raise HTTPException(
                status_code=400,
                detail="Both 'reference_audio_path' and 'reference_audio_text' must be provided together.",
            )
        ext = os.path.splitext(payload.reference_audio_path)[1].lower()
        if ext not in SUPPORTED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Audio format '{ext}' is not supported. Supported formats: {sorted(SUPPORTED_AUDIO_EXTS)}",
            )
        if not os.path.isfile(payload.reference_audio_path):
            raise HTTPException(
                status_code=404,
                detail=f"Reference audio file not found: '{payload.reference_audio_path}'",
            )
        ref_lang = payload.reference_audio_language
        if ref_lang is None:
            gsv_model = model_manager.get(character_key)
            if gsv_model:
                ref_lang = gsv_model.LANGUAGE
            else:
                raise HTTPException(status_code=400, detail="No reference audio language specified.")
        ref_lang = normalize_language(ref_lang)
        if ref_lang not in ['Japanese', 'English', 'Chinese', 'Hybrid-Chinese-English', 'Korean']:
            raise HTTPException(status_code=400, detail=f"Unknown language: '{ref_lang}'")
        ref_config = {
            'audio_path': payload.reference_audio_path,
            'audio_text': payload.reference_audio_text,
            'language': ref_lang,
        }
    elif character_key not in _reference_audios:
        raise HTTPException(status_code=404, detail="Character not found or reference audio not set.")
    else:
        # 提前复制配置快照，避免并发期间被其他请求的 /set_reference_audio 修改。
        ref_config = dict(_reference_audios[character_key])

    loop = asyncio.get_running_loop()
    stream_queue: asyncio.Queue[Union[bytes, None]] = asyncio.Queue()

    def tts_chunk_callback(chunk: Optional[bytes]):
        loop.call_soon_threadsafe(stream_queue.put_nowait, chunk)

    loop.run_in_executor(
        None,
        run_tts_in_background,
        character_key,
        payload.text,
        payload.split_sentence,
        payload.save_path,
        tts_chunk_callback,
        ref_config,
    )

    return StreamingResponse(audio_stream_generator(stream_queue), media_type="audio/wav")


@app.post("/stop", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
def stop_endpoint():
    try:
        tts_player.stop()
        return {"status": "success", "message": "TTS stopped."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear_reference_audio_cache", tags=["Legacy API"], dependencies=[Depends(verify_api_key)])
def clear_reference_audio_cache_endpoint():
    try:
        Internal.clear_reference_audio_cache()
        return {"status": "success", "message": "Reference audio cache cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.include_router(
    build_gateway_router(
        api_version=API_VERSION,
        get_env_api_keys=_get_configured_api_keys,
        is_api_auth_enabled=_is_api_auth_enabled,
        extract_request_api_key=_extract_request_api_key,
        authenticate_api_key=_authenticate_api_key,
        execute_vendor_tts=_execute_vendor_tts,
        get_system_status=system_status_endpoint,
        trim_system_memory=trim_system_memory_endpoint,
        upload_voice_reference=upload_voice_reference_endpoint,
        list_hf_checkpoints=list_hf_checkpoints_endpoint,
        convert_model=convert_model_endpoint,
    )
)


def start_server(host: str = "127.0.0.1", port: int = 8000, workers: int = 1):
    _preload_characters_from_env()
    uvicorn.run(app, host=host, port=port, workers=workers)


def main() -> None:
    server_host = os.getenv("GENIE_HOST", "0.0.0.0")
    server_port = int(os.getenv("GENIE_PORT", "8000"))
    server_workers = int(os.getenv("GENIE_WORKERS", "1"))
    start_server(host=server_host, port=server_port, workers=server_workers)


if __name__ == "__main__":
    main()
