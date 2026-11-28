"""FastAPI router for the built-in Genie-TTS self-hosted Web Gateway (/gateway/*)."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import Internal
from ..ModelManager import model_manager
from ..PredefinedCharacter import CHARA_ALIAS_MAP, CHARA_LANG
from .AudioCodec import MAX_SAMPLE_RATE, MAX_SPEED, MIN_SAMPLE_RATE, MIN_SPEED
from .GatewayStore import (
    ADMIN_COOKIE_NAME,
    gateway_store,
    get_character_models_root,
    is_admin_protected,
    mask_api_key,
    scan_local_character_models,
)
from .VoiceRegistry import voice_registry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic request models
# ---------------------------------------------------------------------------

class AdminLoginRequest(BaseModel):
    password: str = Field(..., min_length=1)


class CreateApiKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    rpm_limit: int = Field(default=0, ge=0, le=6000)


class UpdateApiKeyRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    enabled: Optional[bool] = None
    rpm_limit: Optional[int] = Field(default=None, ge=0, le=6000)


class UpdateGatewaySettingsRequest(BaseModel):
    allow_guest_playground: Optional[bool] = None
    guest_rpm_limit: Optional[int] = Field(default=None, ge=1, le=600)
    guest_max_chars: Optional[int] = Field(default=None, ge=10, le=5000)
    log_max_rows: Optional[int] = Field(default=None, ge=50, le=50000)


class GatewayLoadModelRequest(BaseModel):
    voice_id: str = Field(..., min_length=1)
    predefined: bool = False
    dir_name: Optional[str] = None
    onnx_model_dir: Optional[str] = None
    language: Optional[str] = None


class GatewayPublicTTSRequest(BaseModel):
    voice: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    response_format: str = Field(default="mp3")
    sample_rate: Optional[int] = Field(default=None, ge=MIN_SAMPLE_RATE, le=MAX_SAMPLE_RATE)
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED)
    split_sentence: bool = Field(default=True)
    normalize: bool = Field(default=False)
    pause_ms: int = Field(default=0, ge=0, le=2000)
    stream: bool = Field(default=False)
    reference_id: Optional[str] = None
    sample_steps: Optional[int] = Field(default=None, ge=1, le=64)
    cfg_rate: Optional[float] = Field(default=None, ge=0.0, le=5.0)


class GatewayTrimRequest(BaseModel):
    evict_characters: bool = False
    evict_shared: bool = True
    clear_reference_cache: bool = False
    clear_completed_tasks: bool = False


class GatewayConvertRequest(BaseModel):
    output_dir: str = Field(..., min_length=1)
    ckpt_path: Optional[str] = None
    pth_path: Optional[str] = None
    source_dir: Optional[str] = None
    hf_repo: Optional[str] = None
    ckpt_filter: Optional[str] = None
    pth_filter: Optional[str] = None
    revision: Optional[str] = None
    token: Optional[str] = None
    model_type: Literal["auto", "v2", "v2Pro", "v2ProPlus", "v4", "v5dev", "v5turbo"] = "auto"
    base_model_path: Optional[str] = None
    vocoder_pth_path: Optional[str] = None
    verify: bool = True
    verify_ort: bool = False
    verify_checksum: bool = True
    load_as_voice: Optional[str] = None
    language: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_client_ip(request: Request) -> str:
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    xri = (request.headers.get("x-real-ip") or "").strip()
    if xri:
        return xri
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def is_admin_request(request: Request) -> bool:
    """Return True if admin protection is off OR the request holds a valid admin cookie / password header."""
    if not is_admin_protected():
        return True
    cookie_token = request.cookies.get(ADMIN_COOKIE_NAME)
    if cookie_token and gateway_store.verify_admin_session_token(cookie_token):
        return True
    header_pw = request.headers.get("x-admin-password")
    if header_pw and gateway_store.verify_admin_password(header_pw):
        return True
    return False


def require_admin(request: Request) -> None:
    if not is_admin_request(request):
        raise HTTPException(
            status_code=401,
            detail="Admin unlock required. Please sign in with GENIE_ADMIN_PASSWORD.",
        )


def _sanitize_public_voice(info: Dict[str, Any], *, resident_set: set[str], local_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    vk = info["voice_id"]
    refs_pub = [
        {
            "reference_id": r["reference_id"],
            "display_name": r["display_name"],
            "language": r["language"],
            "is_default": bool(r.get("is_default")),
            "audio_url": f"/gateway/public/references/{vk}/{r['reference_id']}/audio",
        }
        for r in (info.get("references") or [])
    ]
    model_type = info.get("model_type")
    sample_rate = info.get("sample_rate") or 32000
    if not model_type and local_meta is not None:
        model_type = local_meta.get("model_type")
        sample_rate = local_meta.get("sample_rate") or sample_rate
    if not model_type and info.get("predefined"):
        model_type = "v2ProPlus"

    return {
        "voice_id": vk,
        "loaded": bool(info.get("loaded")),
        "ready": bool(info.get("ready")),
        "resident": vk in resident_set,
        "predefined": bool(info.get("predefined")),
        "local_available": local_meta is not None,
        "dir_name": local_meta.get("dir_name") if local_meta else None,
        "language": info.get("language") or (local_meta.get("language_hint") if local_meta else None),
        "model_type": model_type or "v2",
        "sample_rate": int(sample_rate),
        "disk_size_mb": local_meta.get("disk_size_mb") if local_meta else None,
        "aliases": info.get("aliases") or [],
        "default_reference": info.get("default_reference"),
        "references": refs_pub,
    }


def _build_models_catalog(*, include_private_paths: bool) -> Dict[str, Any]:
    resident_set = set(model_manager.loaded_session_characters())
    local_models = scan_local_character_models(loaded_paths=model_manager.character_model_paths)
    local_by_voice: Dict[str, Dict[str, Any]] = {}
    for lm in local_models:
        key = (lm.get("loaded_voice_id") or lm.get("suggested_voice_id") or "").lower()
        if key and key not in local_by_voice:
            local_by_voice[key] = lm

    voices_raw = voice_registry.list_voices(loaded_only=False)
    seen_ids: set[str] = set()
    catalog: List[Dict[str, Any]] = []

    for v in voices_raw:
        vk = v["voice_id"]
        seen_ids.add(vk)
        lm = local_by_voice.get(vk)
        item = _sanitize_public_voice(v, resident_set=resident_set, local_meta=lm)
        if include_private_paths:
            item["model_dir"] = v.get("model_dir") or (lm.get("model_dir") if lm else None)
        catalog.append(item)

    # Also expose locally converted CharacterModels/ folders that haven't been loaded yet
    for lm in local_models:
        vk = (lm.get("suggested_voice_id") or "").lower()
        if not vk or vk in seen_ids:
            continue
        seen_ids.add(vk)
        item = {
            "voice_id": vk,
            "loaded": False,
            "ready": False,
            "resident": False,
            "predefined": vk in CHARA_LANG,
            "local_available": True,
            "dir_name": lm["dir_name"],
            "language": lm.get("language_hint") or CHARA_LANG.get(vk),
            "model_type": lm["model_type"],
            "sample_rate": int(lm["sample_rate"]),
            "disk_size_mb": lm.get("disk_size_mb"),
            "aliases": [],
            "default_reference": None,
            "references": [],
        }
        if include_private_paths:
            item["model_dir"] = lm["model_dir"]
        catalog.append(item)

    # Sort: ready/loaded first, then local available, then predefined alphabetically
    catalog.sort(key=lambda x: (not x["ready"], not x["loaded"], not x["local_available"], x["voice_id"]))

    payload: Dict[str, Any] = {
        "count": len(catalog),
        "models": catalog,
    }
    if include_private_paths:
        payload["local_models"] = local_models
        payload["character_models_dir"] = get_character_models_root()
    return payload


# ---------------------------------------------------------------------------
# Router factory wired by Server.py (avoids circular imports)
# ---------------------------------------------------------------------------

def build_gateway_router(
    *,
    api_version: str,
    get_env_api_keys: Callable[[], List[str]],
    is_api_auth_enabled: Callable[[], bool],
    extract_request_api_key: Callable[[Request], Optional[str]],
    authenticate_api_key: Callable[[Optional[str]], Optional[Dict[str, Any]]],
    execute_vendor_tts: Callable[..., Awaitable[Response]],
    get_system_status: Callable[[], Dict[str, Any]],
    trim_system_memory: Callable[[Optional[Any]], Dict[str, Any]],
    upload_voice_reference: Callable[[str, Request], Awaitable[Dict[str, Any]]],
    list_hf_checkpoints: Callable[..., Awaitable[Dict[str, Any]]],
    convert_model: Callable[[Any], Awaitable[Dict[str, Any]]],
) -> APIRouter:
    router = APIRouter(prefix="/gateway", tags=["Web Gateway"])

    # ---- Auth & Gateway State ----

    @router.get("/auth/state")
    def gateway_auth_state(request: Request):
        settings = gateway_store.get_settings()
        env_keys = get_env_api_keys()
        summary = gateway_store.get_usage_summary()
        return {
            "version": api_version,
            "admin_protected": is_admin_protected(),
            "is_admin": is_admin_request(request),
            "auth_enabled": is_api_auth_enabled(),
            "env_keys_count": len(env_keys),
            "db_keys_count": summary["total_keys"],
            "allow_guest_playground": settings["allow_guest_playground"],
            "guest_rpm_limit": settings["guest_rpm_limit"],
            "guest_max_chars": settings["guest_max_chars"],
        }

    @router.post("/auth/login")
    def gateway_admin_login(payload: AdminLoginRequest):
        if is_admin_protected() and not gateway_store.verify_admin_password(payload.password):
            raise HTTPException(status_code=401, detail="Invalid admin password.")
        resp = JSONResponse({"status": "ok", "is_admin": True, "admin_protected": is_admin_protected()})
        if is_admin_protected():
            token = gateway_store.create_admin_session_token()
            resp.set_cookie(
                key=ADMIN_COOKIE_NAME,
                value=token,
                httponly=True,
                samesite="lax",
                path="/",
                max_age=7 * 86400,
            )
        return resp

    @router.post("/auth/logout")
    def gateway_admin_logout():
        resp = JSONResponse({"status": "ok", "is_admin": not is_admin_protected()})
        resp.delete_cookie(key=ADMIN_COOKIE_NAME, path="/")
        return resp

    # ---- Public Catalog, Reference Audio Preview & Controlled Trial Synthesis ----

    @router.get("/public/models")
    def gateway_public_models(request: Request):
        return _build_models_catalog(include_private_paths=is_admin_request(request))

    @router.get("/public/references/{voice_id}/{reference_id}/audio")
    def gateway_public_reference_audio(voice_id: str, reference_id: str):
        vk = voice_registry.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        try:
            ref_cfg, _ = voice_registry.resolve_reference_config(vk, reference_id=reference_id)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        audio_path = ref_cfg.get("audio_path") or ""
        if not audio_path or not os.path.isfile(audio_path):
            raise HTTPException(status_code=404, detail="Reference audio file not found.")
        mime, _ = mimetypes.guess_type(audio_path)
        return FileResponse(audio_path, media_type=mime or "audio/wav")

    @router.post("/public/tts")
    async def gateway_public_tts(payload: GatewayPublicTTSRequest, request: Request):
        client_ip = get_client_ip(request)
        token = extract_request_api_key(request)

        # 1. Explicit API key takes priority (acts identically to /v1/tts with key tracking)
        if token:
            key_info = authenticate_api_key(token)
            if key_info is None:
                raise HTTPException(status_code=401, detail="Invalid or disabled API key.")
            rpm = int(key_info.get("rpm_limit") or 0)
            if rpm > 0:
                allowed, retry_after = gateway_store.check_rate_limit(f"key:{key_info['id']}", rpm)
                if not allowed:
                    gateway_store.record_request(
                        source="api",
                        endpoint="/gateway/public/tts",
                        status_code=429,
                        key_id=key_info["id"],
                        key_name=key_info["name"],
                        client_ip=client_ip,
                        voice_id=payload.voice,
                        char_count=len(payload.text.strip()),
                        error_message="API key rate limit exceeded",
                    )
                    raise HTTPException(
                        status_code=429,
                        detail=f"Rate limit exceeded ({rpm} req/min). Retry in {retry_after}s.",
                        headers={"Retry-After": str(retry_after)},
                    )
            request.state.api_key_info = key_info
            request.state.gateway_source = "api"
        # 2. Unlocked admin (or local unprotected mode)
        elif is_admin_request(request):
            request.state.api_key_info = None
            request.state.gateway_source = "admin"
        # 3. Public guest trial (guarded by toggle + max chars + per-IP RPM)
        else:
            settings = gateway_store.get_settings()
            if not settings["allow_guest_playground"]:
                raise HTTPException(
                    status_code=403,
                    detail="Guest online synthesis is disabled. Provide an API key or unlock admin mode.",
                )
            text_len = len(payload.text.strip())
            max_chars = int(settings["guest_max_chars"])
            if text_len > max_chars:
                raise HTTPException(
                    status_code=400,
                    detail=f"Guest synthesis text exceeds limit of {max_chars} characters (got {text_len}).",
                )
            guest_rpm = int(settings["guest_rpm_limit"])
            allowed, retry_after = gateway_store.check_rate_limit(f"ip:{client_ip}", guest_rpm)
            if not allowed:
                gateway_store.record_request(
                    source="guest",
                    endpoint="/gateway/public/tts",
                    status_code=429,
                    client_ip=client_ip,
                    voice_id=payload.voice,
                    char_count=text_len,
                    error_message="Guest IP rate limit exceeded",
                )
                raise HTTPException(
                    status_code=429,
                    detail=f"Guest rate limit exceeded ({guest_rpm} req/min). Retry in {retry_after}s.",
                    headers={"Retry-After": str(retry_after)},
                )
            request.state.api_key_info = None
            request.state.gateway_source = "guest"

        return await execute_vendor_tts(
            request=request,
            voice=payload.voice,
            text=payload.text,
            response_format=payload.response_format,
            return_type="binary",
            stream=payload.stream,
            sample_rate=payload.sample_rate,
            speed=payload.speed,
            split_sentence=payload.split_sentence,
            normalize=payload.normalize,
            pause_ms=payload.pause_ms,
            reference_id=payload.reference_id,
            sample_steps=payload.sample_steps,
            cfg_rate=payload.cfg_rate,
        )

    # ---- Admin: Models, References & Conversion ----

    @router.get("/admin/models", dependencies=[Depends(require_admin)])
    def gateway_admin_models():
        return _build_models_catalog(include_private_paths=True)

    @router.post("/admin/models/load", dependencies=[Depends(require_admin)])
    async def gateway_admin_load_model(payload: GatewayLoadModelRequest):
        raw_id = payload.voice_id.strip()
        is_predef = payload.predefined or (
            not payload.dir_name and not payload.onnx_model_dir and raw_id.lower() in CHARA_ALIAS_MAP
        )

        def _do_load() -> str:
            if is_predef:
                return voice_registry.load_predefined_voice(raw_id)

            model_dir = payload.onnx_model_dir
            if not model_dir and payload.dir_name:
                root = get_character_models_root()
                candidate = os.path.abspath(os.path.join(root, payload.dir_name))
                if not candidate.startswith(os.path.abspath(root)):
                    raise ValueError("Invalid local model directory path.")
                tts_sub = os.path.join(candidate, "tts_models")
                model_dir = tts_sub if os.path.isdir(tts_sub) else candidate

            if not model_dir:
                raise ValueError("Provide either 'predefined: true', 'dir_name', or 'onnx_model_dir'.")
            lang = payload.language or "zh"
            Internal.load_character(character_name=raw_id, onnx_model_dir=model_dir, language=lang)
            vk = raw_id.lower()
            # If the parent folder has prompt_wav.json, auto-index presets too
            voice_registry.register_predefined_presets(vk, os.path.dirname(os.path.normpath(model_dir)))
            voice_registry.register_predefined_presets(vk, os.path.normpath(model_dir))
            return vk

        try:
            vk = await asyncio.to_thread(_do_load)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Gateway load model failed: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {"status": "ok", "voice": voice_registry.get_voice_info(vk)}

    @router.delete("/admin/models/{voice_id}", dependencies=[Depends(require_admin)])
    def gateway_admin_unload_model(voice_id: str):
        vk = voice_registry.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        Internal.unload_character(character_name=vk)
        voice_registry.on_voice_unloaded(vk)
        return {"status": "ok", "voice_id": vk}

    @router.post("/admin/models/{voice_id}/references/upload", dependencies=[Depends(require_admin)])
    async def gateway_admin_upload_ref(voice_id: str, request: Request):
        return await upload_voice_reference(voice_id, request)

    @router.delete("/admin/models/{voice_id}/references/{reference_id}", dependencies=[Depends(require_admin)])
    def gateway_admin_delete_ref(voice_id: str, reference_id: str):
        deleted = voice_registry.delete_reference(voice_id, reference_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Reference preset '{reference_id}' not found.")
        return {"status": "ok", "voice_id": voice_id.lower(), "reference_id": reference_id.lower()}

    @router.get("/admin/convert/hf", dependencies=[Depends(require_admin)])
    async def gateway_admin_list_hf(
        repo: str = Query(..., min_length=1),
        revision: Optional[str] = Query(default=None),
        token: Optional[str] = Query(default=None),
    ):
        return await list_hf_checkpoints(repo=repo, revision=revision, token=token)

    @router.post("/admin/convert", dependencies=[Depends(require_admin)])
    async def gateway_admin_convert(payload: GatewayConvertRequest):
        return await convert_model(payload)

    # ---- Admin: API Key Management ----

    @router.get("/admin/keys", dependencies=[Depends(require_admin)])
    def gateway_admin_list_keys():
        env_keys = [
            {
                "id": f"env_{idx + 1}",
                "name": f"GENIE_API_KEY #{idx + 1}",
                "key_prefix": mask_api_key(k),
                "source": "env",
                "enabled": True,
            }
            for idx, k in enumerate(get_env_api_keys())
        ]
        return {
            "auth_enabled": is_api_auth_enabled(),
            "keys": gateway_store.list_keys(include_value=True),
            "env_keys": env_keys,
        }

    @router.post("/admin/keys", dependencies=[Depends(require_admin)])
    def gateway_admin_create_key(payload: CreateApiKeyRequest):
        try:
            item = gateway_store.create_key(name=payload.name, rpm_limit=payload.rpm_limit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "key": item}

    @router.patch("/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
    def gateway_admin_update_key(key_id: str, payload: UpdateApiKeyRequest):
        try:
            updated = gateway_store.update_key(
                key_id,
                name=payload.name,
                enabled=payload.enabled,
                rpm_limit=payload.rpm_limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found.")
        return {"status": "ok", "key": updated}

    @router.delete("/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
    def gateway_admin_delete_key(key_id: str):
        if not gateway_store.delete_key(key_id):
            raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found.")
        return {"status": "ok", "id": key_id}

    # ---- Admin: Status Overview, Memory Trim, Logs & Settings ----

    @router.get("/admin/overview", dependencies=[Depends(require_admin)])
    def gateway_admin_overview():
        return {
            "system": get_system_status(),
            "usage": gateway_store.get_usage_summary(),
            "settings": gateway_store.get_settings(),
            "admin_protected": is_admin_protected(),
        }

    @router.post("/admin/system/trim", dependencies=[Depends(require_admin)])
    def gateway_admin_trim(payload: Optional[GatewayTrimRequest] = None):
        return trim_system_memory(payload)

    @router.get("/admin/logs", dependencies=[Depends(require_admin)])
    def gateway_admin_logs(
        key_id: Optional[str] = Query(default=None),
        voice_id: Optional[str] = Query(default=None),
        source: Optional[str] = Query(default=None),
        status_group: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ):
        return gateway_store.list_logs(
            key_id=key_id,
            voice_id=voice_id,
            source=source,
            status_group=status_group,
            limit=limit,
            offset=offset,
        )

    @router.delete("/admin/logs", dependencies=[Depends(require_admin)])
    def gateway_admin_clear_logs():
        deleted = gateway_store.clear_logs()
        return {"status": "ok", "deleted": deleted}

    @router.get("/admin/settings", dependencies=[Depends(require_admin)])
    def gateway_admin_get_settings():
        return gateway_store.get_settings()

    @router.patch("/admin/settings", dependencies=[Depends(require_admin)])
    def gateway_admin_update_settings(payload: UpdateGatewaySettingsRequest):
        updated = gateway_store.update_settings(
            allow_guest_playground=payload.allow_guest_playground,
            guest_rpm_limit=payload.guest_rpm_limit,
            guest_max_chars=payload.guest_max_chars,
            log_max_rows=payload.log_max_rows,
        )
        return {"status": "ok", "settings": updated}

    return router
