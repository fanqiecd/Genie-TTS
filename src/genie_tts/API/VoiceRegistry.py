"""Voice & multi-reference (emotion/style) preset registry synchronized with Internal state."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .. import Internal
from ..Audio.ReferenceAudio import ReferenceAudio
from ..ModelManager import model_manager
from ..PredefinedCharacter import CHARA_ALIAS_MAP, CHARA_LANG
from ..Utils.Language import normalize_language
from .AudioCodec import decode_base64_audio, detect_audio_extension

logger = logging.getLogger(__name__)

VALID_LANGUAGES = ("Japanese", "English", "Chinese", "Hybrid-Chinese-English", "Korean")

# Standard OpenAI voice names that can map to GENIE_DEFAULT_VOICE or the active loaded voice.
OPENAI_VOICE_ALIASES = frozenset(
    {
        "alloy",
        "ash",
        "ballad",
        "coral",
        "echo",
        "fable",
        "onyx",
        "nova",
        "sage",
        "shimmer",
        "verse",
        "default",
    }
)

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_\-]+")


@dataclass
class ReferencePreset:
    reference_id: str
    display_name: str
    audio_path: str
    audio_text: str
    language: str
    managed_file: bool = False

    def to_ref_config(self) -> Dict[str, str]:
        return {
            "audio_path": self.audio_path,
            "audio_text": self.audio_text,
            "language": self.language,
        }

    def to_dict(self, is_default: bool = False) -> Dict[str, Any]:
        return {
            "reference_id": self.reference_id,
            "display_name": self.display_name,
            "audio_path": self.audio_path,
            "audio_text": self.audio_text,
            "language": self.language,
            "is_default": is_default,
            "managed_file": self.managed_file,
        }


def _sanitize_slug(raw: str, fallback: str = "ref") -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw.strip().lower()).strip("_")
    return cleaned[:64] if cleaned else fallback


def _get_uploaded_refs_dir() -> str:
    env_dir = os.getenv("GENIE_UPLOADED_REFS_DIR", "").strip()
    if env_dir:
        return os.path.abspath(env_dir)
    base = os.getenv("GENIE_REFERENCE_AUDIOS_DIR", "").strip()
    if base:
        return os.path.abspath(os.path.join(base, "_uploaded"))
    return os.path.abspath(os.path.join("ReferenceAudios", "_uploaded"))


def _get_max_upload_bytes() -> int:
    try:
        mb = int(os.getenv("GENIE_MAX_UPLOAD_MB", "20"))
    except ValueError:
        mb = 20
    return max(1, mb) * 1024 * 1024


class VoiceRegistry:
    """Manages voices, aliases, and named emotion/style reference audio presets."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # voice_key -> {reference_key -> ReferencePreset}
        self._presets: Dict[str, Dict[str, ReferencePreset]] = {}
        # voice_key -> default reference_key
        self._default_ref_id: Dict[str, str] = {}

    def clear(self) -> None:
        with self._lock:
            self._presets.clear()
            self._default_ref_id.clear()

    def parse_voice_spec(self, voice: str, explicit_reference_id: Optional[str] = None) -> Tuple[str, Optional[str]]:
        """Parse ``'voice'`` or ``'voice:reference_id'`` shorthand."""
        raw = voice.strip()
        ref_id = explicit_reference_id.strip() if explicit_reference_id else None
        if ":" in raw and not ref_id:
            v_part, r_part = raw.split(":", 1)
            if v_part.strip() and r_part.strip():
                return v_part.strip(), r_part.strip()
        return raw, ref_id

    def resolve_voice_key(
        self,
        voice: str,
        *,
        allow_openai_fallback: bool = True,
        auto_load_predefined: Optional[bool] = None,
    ) -> str:
        """Resolve an external voice ID / alias into a canonical lowercased character key."""
        raw = voice.strip().lower()
        if not raw:
            raise ValueError("Voice identifier cannot be empty.")

        # 1. Already loaded or already has a reference audio configured
        if raw in model_manager.character_model_paths or raw in Internal._reference_audios:
            return raw

        # 2. Predefined alias (e.g. '圣园未花' -> 'mika', '37' -> 'thirtyseven')
        canonical = CHARA_ALIAS_MAP.get(raw)
        if canonical is not None:
            if canonical in model_manager.character_model_paths or canonical in Internal._reference_audios:
                return canonical

            should_auto = (
                auto_load_predefined
                if auto_load_predefined is not None
                else os.getenv("GENIE_AUTO_LOAD_PREDEFINED", "0").strip().lower() in {"1", "true", "yes", "y"}
            )
            if should_auto:
                logger.info("Auto-loading predefined voice '%s' on demand.", canonical)
                self.load_predefined_voice(canonical)
                return canonical
            return canonical

        # 3. Standard OpenAI voice aliases -> GENIE_DEFAULT_VOICE or sole loaded voice
        if allow_openai_fallback and raw in OPENAI_VOICE_ALIASES:
            default_env = os.getenv("GENIE_DEFAULT_VOICE", "").strip().lower()
            if default_env:
                return self.resolve_voice_key(
                    default_env,
                    allow_openai_fallback=False,
                    auto_load_predefined=auto_load_predefined,
                )
            loaded = sorted(
                set(model_manager.character_model_paths.keys()) | set(Internal._reference_audios.keys())
            )
            if len(loaded) == 1:
                return loaded[0]
            if len(loaded) > 1:
                return loaded[0]

        return raw

    def register_predefined_presets(self, canonical_name: str, model_root_dir: str) -> None:
        """Scan a predefined character's ``prompt_wav.json`` and register all style/emotion presets."""
        json_path = os.path.join(model_root_dir, "prompt_wav.json")
        if not os.path.isfile(json_path):
            return
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                prompt_wav_dict = json.load(fh)
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", json_path, exc)
            return

        lang = CHARA_LANG.get(canonical_name, "Japanese")
        with self._lock:
            voice_presets = self._presets.setdefault(canonical_name, {})
            for style_name, info in prompt_wav_dict.items():
                if not isinstance(info, dict) or "wav" not in info or "text" not in info:
                    continue
                wav_path = os.path.join(model_root_dir, "prompt_wav", info["wav"])
                if not os.path.isfile(wav_path):
                    continue
                ref_key = style_name.strip().lower()
                preset = ReferencePreset(
                    reference_id=ref_key,
                    display_name=style_name,
                    audio_path=wav_path,
                    audio_text=info["text"],
                    language=lang,
                    managed_file=False,
                )
                voice_presets[ref_key] = preset
                if ref_key == "normal":
                    self._default_ref_id[canonical_name] = "normal"

    def load_predefined_voice(self, character_name: str) -> str:
        """Load a predefined character and register all of its reference presets."""
        canonical = CHARA_ALIAS_MAP.get(character_name.strip().lower())
        if canonical is None:
            raise KeyError(
                f"Unknown predefined character '{character_name}'. Available: {sorted(CHARA_LANG.keys())}"
            )
        Internal.load_predefined_character(character_name=canonical)
        # Discover its local root dir from model_manager.character_model_paths to index all prompt_wav.json styles
        tts_models_dir = model_manager.character_model_paths.get(canonical, "")
        if tts_models_dir:
            root_dir = os.path.dirname(os.path.normpath(tts_models_dir))
            self.register_predefined_presets(canonical, root_dir)
        # Ensure at least the active reference from Internal._reference_audios is recorded
        self.sync_from_internal(canonical)
        return canonical

    def sync_from_internal(self, voice_key: str) -> None:
        """Ensure any reference set via legacy ``Internal.set_reference_audio`` appears in the registry."""
        vk = voice_key.lower()
        ref = Internal._reference_audios.get(vk)
        if not ref:
            return
        with self._lock:
            voice_presets = self._presets.setdefault(vk, {})
            default_id = self._default_ref_id.get(vk, "default")
            existing = voice_presets.get(default_id)
            if (
                existing is None
                or existing.audio_path != ref["audio_path"]
                or existing.audio_text != ref["audio_text"]
                or existing.language != ref["language"]
            ):
                voice_presets["default"] = ReferencePreset(
                    reference_id="default",
                    display_name="default",
                    audio_path=ref["audio_path"],
                    audio_text=ref["audio_text"],
                    language=ref["language"],
                    managed_file=False,
                )
                self._default_ref_id[vk] = "default"

    def save_uploaded_audio(
        self,
        raw_bytes: bytes,
        *,
        voice_key: str,
        reference_id: str,
        filename_hint: Optional[str] = None,
    ) -> str:
        """Persist uploaded reference audio bytes using content-addressed naming."""
        max_bytes = _get_max_upload_bytes()
        if not raw_bytes:
            raise ValueError("Uploaded audio payload is empty.")
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Uploaded audio exceeds maximum size ({max_bytes // (1024 * 1024)} MB).")

        ext = detect_audio_extension(raw_bytes, hint=filename_hint)
        if ext not in Internal.SUPPORTED_AUDIO_EXTS:
            raise ValueError(
                f"Audio format '{ext}' is not supported. Supported: {sorted(Internal.SUPPORTED_AUDIO_EXTS)}"
            )

        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        safe_voice = _sanitize_slug(voice_key, "voice")
        safe_ref = _sanitize_slug(reference_id, "ref")
        upload_dir = _get_uploaded_refs_dir()
        os.makedirs(upload_dir, exist_ok=True)
        dest_path = os.path.join(upload_dir, f"{safe_voice}_{safe_ref}_{digest}{ext}")
        if not os.path.isfile(dest_path):
            with open(dest_path, "wb") as fh:
                fh.write(raw_bytes)
        return dest_path

    def register_reference(
        self,
        *,
        voice_id: str,
        audio_text: str,
        reference_id: str = "default",
        audio_path: Optional[str] = None,
        audio_base64: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_format: Optional[str] = None,
        language: Optional[str] = None,
        set_as_default: bool = True,
        validate_audio: bool = True,
    ) -> ReferencePreset:
        """Register a named reference audio preset from path, base64, or raw bytes."""
        voice_key = self.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        ref_key = reference_id.strip().lower() or "default"

        managed = False
        resolved_path = audio_path
        if audio_bytes is not None:
            resolved_path = self.save_uploaded_audio(
                audio_bytes,
                voice_key=voice_key,
                reference_id=ref_key,
                filename_hint=audio_format,
            )
            managed = True
        elif audio_base64 is not None:
            raw_bytes, ext = decode_base64_audio(
                audio_base64,
                format_hint=audio_format,
                max_bytes=_get_max_upload_bytes(),
            )
            resolved_path = self.save_uploaded_audio(
                raw_bytes,
                voice_key=voice_key,
                reference_id=ref_key,
                filename_hint=ext,
            )
            managed = True

        if not resolved_path:
            raise ValueError("One of 'audio_path', 'audio_base64', or uploaded audio file must be provided.")

        ext = os.path.splitext(resolved_path)[1].lower()
        if ext not in Internal.SUPPORTED_AUDIO_EXTS:
            raise ValueError(
                f"Audio format '{ext}' is not supported. Supported formats: {sorted(Internal.SUPPORTED_AUDIO_EXTS)}"
            )
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(f"Reference audio file not found: '{resolved_path}'")

        resolved_lang = language
        if resolved_lang is None:
            resolved_lang = model_manager.character_to_language.get(voice_key)
            if resolved_lang is None:
                gsv_model = model_manager.get(voice_key)
                if gsv_model:
                    resolved_lang = gsv_model.LANGUAGE
                elif voice_key in CHARA_LANG:
                    resolved_lang = CHARA_LANG[voice_key]
            if resolved_lang is None:
                raise ValueError("No reference audio language specified and voice language is unknown.")

        resolved_lang = normalize_language(resolved_lang)
        if resolved_lang not in VALID_LANGUAGES:
            raise ValueError(f"Unknown language: '{resolved_lang}'. Valid: {', '.join(VALID_LANGUAGES)}")

        if set_as_default:
            if validate_audio:
                Internal.set_reference_audio(
                    character_name=voice_key,
                    audio_path=resolved_path,
                    audio_text=audio_text,
                    language=resolved_lang,
                )
            else:
                Internal._reference_audios[voice_key] = {
                    "audio_path": resolved_path,
                    "audio_text": audio_text,
                    "language": resolved_lang,
                }
        elif validate_audio:
            # Pre-validate & warm ReferenceAudio LRU cache cleanly
            ReferenceAudio(prompt_wav=resolved_path, prompt_text=audio_text, language=resolved_lang)

        preset = ReferencePreset(
            reference_id=ref_key,
            display_name=reference_id.strip() or "default",
            audio_path=resolved_path,
            audio_text=audio_text,
            language=resolved_lang,
            managed_file=managed,
        )
        with self._lock:
            voice_presets = self._presets.setdefault(voice_key, {})
            voice_presets[ref_key] = preset
            if set_as_default or voice_key not in self._default_ref_id:
                self._default_ref_id[voice_key] = ref_key
        return preset

    def resolve_reference_config(
        self,
        voice_key: str,
        *,
        reference_id: Optional[str] = None,
        reference_audio_path: Optional[str] = None,
        reference_audio_base64: Optional[str] = None,
        reference_audio_format: Optional[str] = None,
        reference_audio_text: Optional[str] = None,
        reference_audio_language: Optional[str] = None,
    ) -> Tuple[Dict[str, str], str]:
        """Resolve effective reference audio configuration for a synthesis request.

        Returns ``(ref_config_dict, effective_reference_id)``.
        """
        vk = voice_key.lower()

        # 1. Per-request inline override (path or base64)
        has_inline_audio = reference_audio_path is not None or reference_audio_base64 is not None
        if has_inline_audio or reference_audio_text is not None:
            if not has_inline_audio or reference_audio_text is None:
                raise ValueError(
                    "Inline reference override requires 'reference_audio_text' together with "
                    "'reference_audio_path' or 'reference_audio_base64'."
                )
            if reference_audio_base64 is not None:
                raw_bytes, ext = decode_base64_audio(
                    reference_audio_base64,
                    format_hint=reference_audio_format,
                    max_bytes=_get_max_upload_bytes(),
                )
                resolved_path = self.save_uploaded_audio(
                    raw_bytes,
                    voice_key=vk,
                    reference_id="inline",
                    filename_hint=ext,
                )
            else:
                resolved_path = reference_audio_path or ""
                ext = os.path.splitext(resolved_path)[1].lower()
                if ext not in Internal.SUPPORTED_AUDIO_EXTS:
                    raise ValueError(
                        f"Audio format '{ext}' is not supported. Supported: {sorted(Internal.SUPPORTED_AUDIO_EXTS)}"
                    )
                if not os.path.isfile(resolved_path):
                    raise FileNotFoundError(f"Reference audio file not found: '{resolved_path}'")

            ref_lang = reference_audio_language
            if ref_lang is None:
                ref_lang = model_manager.character_to_language.get(vk)
                if ref_lang is None:
                    gsv_model = model_manager.get(vk)
                    if gsv_model:
                        ref_lang = gsv_model.LANGUAGE
                    elif vk in CHARA_LANG:
                        ref_lang = CHARA_LANG[vk]
                if ref_lang is None:
                    raise ValueError("No reference audio language specified.")
            ref_lang = normalize_language(ref_lang)
            if ref_lang not in VALID_LANGUAGES:
                raise ValueError(f"Unknown language: '{ref_lang}'")
            return (
                {
                    "audio_path": resolved_path,
                    "audio_text": reference_audio_text,
                    "language": ref_lang,
                },
                "inline",
            )

        # 2. Named reference preset
        self.sync_from_internal(vk)
        with self._lock:
            voice_presets = self._presets.get(vk, {})
            if reference_id:
                req_key = reference_id.strip().lower()
                if req_key in voice_presets:
                    preset = voice_presets[req_key]
                    return preset.to_ref_config(), preset.reference_id
                raise KeyError(
                    f"Reference preset '{reference_id}' not found for voice '{vk}'. "
                    f"Available: {sorted(voice_presets.keys())}"
                )

            # 3. Default preset or Internal._reference_audios fallback
            if vk in Internal._reference_audios:
                default_id = self._default_ref_id.get(vk, "default")
                return dict(Internal._reference_audios[vk]), default_id

            default_id = self._default_ref_id.get(vk)
            if default_id and default_id in voice_presets:
                preset = voice_presets[default_id]
                return preset.to_ref_config(), preset.reference_id

        raise KeyError(f"Voice '{vk}' not found or no reference audio is configured.")

    def list_references(self, voice_id: str) -> List[Dict[str, Any]]:
        vk = self.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        self.sync_from_internal(vk)
        with self._lock:
            presets = self._presets.get(vk, {})
            default_id = self._default_ref_id.get(vk)
            return [
                preset.to_dict(is_default=(key == default_id))
                for key, preset in sorted(presets.items())
            ]

    def delete_reference(self, voice_id: str, reference_id: str) -> bool:
        vk = self.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        rk = reference_id.strip().lower()
        with self._lock:
            presets = self._presets.get(vk)
            if not presets or rk not in presets:
                return False
            removed = presets.pop(rk)
            if self._default_ref_id.get(vk) == rk:
                if presets:
                    new_default_key = next(iter(sorted(presets.keys())))
                    self._default_ref_id[vk] = new_default_key
                    Internal._reference_audios[vk] = presets[new_default_key].to_ref_config()
                else:
                    self._default_ref_id.pop(vk, None)
                    Internal._reference_audios.pop(vk, None)
        if removed.managed_file and os.path.isfile(removed.audio_path):
            # Only remove if no other preset still points to the same deduplicated file
            with self._lock:
                still_used = any(
                    p.audio_path == removed.audio_path
                    for voice_map in self._presets.values()
                    for p in voice_map.values()
                )
            if not still_used:
                try:
                    os.remove(removed.audio_path)
                except OSError:
                    pass
        return True

    def on_voice_unloaded(self, voice_id: str) -> None:
        vk = voice_id.strip().lower()
        with self._lock:
            self._presets.pop(vk, None)
            self._default_ref_id.pop(vk, None)

    def get_voice_info(self, voice_id: str) -> Optional[Dict[str, Any]]:
        vk = self.resolve_voice_key(voice_id, allow_openai_fallback=False, auto_load_predefined=False)
        is_loaded = vk in model_manager.character_model_paths or vk in model_manager.character_to_model
        is_predefined = vk in CHARA_LANG
        has_ref = vk in Internal._reference_audios
        if not (is_loaded or is_predefined or has_ref):
            return None

        self.sync_from_internal(vk)
        aliases = sorted(alias for alias, target in CHARA_ALIAS_MAP.items() if target == vk and alias != vk)
        language = model_manager.character_to_language.get(vk) or CHARA_LANG.get(vk)
        if not language and vk in Internal._reference_audios:
            language = Internal._reference_audios[vk].get("language")

        refs = self.list_references(vk)
        with self._lock:
            default_ref = self._default_ref_id.get(vk)
        return {
            "voice_id": vk,
            "loaded": is_loaded,
            "ready": is_loaded and (has_ref or bool(refs)),
            "predefined": is_predefined,
            "language": language,
            "model_type": model_manager.get_character_model_type(vk) if is_loaded else None,
            "sample_rate": model_manager.get_character_sample_rate(vk) if is_loaded else 32000,
            "aliases": aliases,
            "model_dir": model_manager.character_model_paths.get(vk),
            "default_reference": default_ref,
            "references": refs,
        }

    def list_voices(
        self,
        *,
        loaded_only: bool = False,
        language: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        all_keys = set(model_manager.character_model_paths.keys()) | set(Internal._reference_audios.keys())
        if not loaded_only:
            all_keys |= set(CHARA_LANG.keys())

        lang_filter = normalize_language(language) if language else None
        items: List[Dict[str, Any]] = []
        for vk in sorted(all_keys):
            info = self.get_voice_info(vk)
            if info is None:
                continue
            if loaded_only and not info["loaded"]:
                continue
            if lang_filter and info.get("language") != lang_filter:
                continue
            items.append(info)
        return items


voice_registry = VoiceRegistry()
