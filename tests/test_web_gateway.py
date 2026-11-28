"""Tests for the built-in self-hosted Genie-TTS Web Gateway (SQLite store, auth, keys, models, guest trial, logs, WebUI)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS_DIR = ROOT / "tests"
for p in (str(ROOT), str(SRC), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Ensure dummy GenieData exists before importing genie_tts in offline test runs
import test_issue_fixes  # noqa: F401, E402

from genie_tts import Internal, Server  # noqa: E402
from genie_tts.API.GatewayStore import (  # noqa: E402
    GatewayStore,
    gateway_store,
    mask_api_key,
    scan_local_character_models,
)
from genie_tts.API.VoiceRegistry import voice_registry  # noqa: E402
from genie_tts.Core.Inference import tts_client  # noqa: E402
from genie_tts.ModelManager import model_manager  # noqa: E402


@dataclass
class _StubModel:
    LANGUAGE: str = "Chinese"
    T2S_ENCODER: object = None
    T2S_FIRST_STAGE_DECODER: object = None
    T2S_STAGE_DECODER: object = None
    VITS: object = None
    PROMPT_ENCODER: object = None
    MODEL_TYPE: str = "v5turbo"
    SAMPLE_RATE: int = 48000
    CFM_DIT: object = None


def _write_wav(path: Path, sr: int = 32000, seconds: float = 0.2) -> Path:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    sig = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")
    return path


def _touch_v2_dir(d: Path, with_prompt_encoder: bool = False) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for f in (
        "t2s_encoder_fp32.bin",
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_shared_fp16.bin",
        "t2s_stage_decoder_fp32.onnx",
        "vits_fp16.bin",
        "vits_fp32.onnx",
    ):
        (d / f).write_bytes(b"0" * 16)
    if with_prompt_encoder:
        (d / "prompt_encoder_fp32.onnx").write_bytes(b"0" * 16)
        (d / "prompt_encoder_fp16.bin").write_bytes(b"0" * 16)
    return d


def _touch_v5_dir(d: Path, model_type: str = "v5turbo") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for f in (
        "t2s_encoder_fp32.bin",
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_shared_fp16.bin",
        "t2s_stage_decoder_fp32.onnx",
        "v4_ref_enc_fp32.onnx",
        "v4_ref_enc_fp16.bin",
        "v4_encp_fp32.onnx",
        "v4_encp_fp16.bin",
        "cfm_cond_fp32.onnx",
        "cfm_cond_fp16.bin",
        "cfm_dit_fp32.onnx",
        "cfm_dit_fp16.bin",
    ):
        (d / f).write_bytes(b"0" * 16)
    (d / "model_config.json").write_text(
        json.dumps({"model_type": model_type, "sample_rate": 48000}),
        encoding="utf-8",
    )
    return d


@pytest.fixture
def gw_env(tmp_path, monkeypatch):
    """Prepare isolated GatewayStore, stub voice, and FastAPI TestClient."""
    monkeypatch.delenv("GENIE_API_KEY", raising=False)
    monkeypatch.delenv("GENIE_API_KEYS", raising=False)
    monkeypatch.setenv("GENIE_CHARACTER_MODELS_DIR", str(tmp_path / "CharacterModels"))

    ref_wav = _write_wav(tmp_path / "ref.wav")
    stub = _StubModel()

    orig_paths = dict(model_manager.character_model_paths)
    orig_langs = dict(model_manager.character_to_language)
    orig_meta = dict(model_manager.character_model_meta)
    orig_models = dict(model_manager.character_to_model)

    model_manager.character_model_paths.clear()
    model_manager.character_to_language.clear()
    model_manager.character_model_meta.clear()
    model_manager.character_to_model.clear()

    model_manager.character_model_paths["demo_v5"] = str(tmp_path / "CharacterModels" / "demo_v5")
    model_manager.character_to_language["demo_v5"] = "Chinese"
    model_manager.character_model_meta["demo_v5"] = {"model_type": "v5turbo", "sample_rate": 48000}

    monkeypatch.setattr(model_manager, "get", lambda vk: stub if vk.lower() == "demo_v5" else None)
    monkeypatch.setattr("genie_tts.API.SynthesisEngine.ReferenceAudio", lambda **kwargs: object())
    monkeypatch.setattr(
        tts_client,
        "tts",
        lambda **kwargs: np.full((4800,), 0.1, dtype=np.float32),
    )

    Internal._reference_audios.clear()
    voice_registry.clear()
    voice_registry.register_reference(
        voice_id="demo_v5",
        reference_id="default",
        audio_path=str(ref_wav),
        audio_text="参考音频",
        language="zh",
        set_as_default=True,
        validate_audio=False,
    )

    client = TestClient(Server.app)
    yield client, tmp_path, ref_wav

    model_manager.character_model_paths.clear()
    model_manager.character_model_paths.update(orig_paths)
    model_manager.character_to_language.clear()
    model_manager.character_to_language.update(orig_langs)
    model_manager.character_model_meta.clear()
    model_manager.character_model_meta.update(orig_meta)
    model_manager.character_to_model.clear()
    model_manager.character_to_model.update(orig_models)
    Internal._reference_audios.clear()
    voice_registry.clear()


# ---------------------------------------------------------------------------
# 1. SQLite GatewayStore & Local CharacterModels Scanner Tests
# ---------------------------------------------------------------------------

class TestGatewayStoreAndScanner:
    def test_key_lifecycle_persistence_and_masking(self, tmp_path, monkeypatch):
        db_path = tmp_path / "persist.db"
        monkeypatch.setenv("GENIE_GATEWAY_DB_PATH", str(db_path))

        store1 = GatewayStore()
        assert store1.has_any_keys() is False
        created = store1.create_key("OpenWebUI", rpm_limit=30)
        assert created["key_value"].startswith("sk-genie-")
        assert created["key_prefix"] == mask_api_key(created["key_value"])
        assert store1.has_any_keys() is True
        assert store1.verify_db_key(created["key_value"])["id"] == created["id"]

        # Re-open fresh instance against the same SQLite file to verify persistence
        store1.close()
        store2 = GatewayStore()
        listed = store2.list_keys(include_value=True)
        assert len(listed) == 1
        assert listed[0]["key_value"] == created["key_value"]
        assert listed[0]["rpm_limit"] == 30

        # Disable key -> verify_db_key must reject, yet has_any_keys stays True!
        store2.update_key(created["id"], enabled=False, name="Renamed", rpm_limit=10)
        assert store2.verify_db_key(created["key_value"]) is None
        assert store2.has_any_keys() is True
        assert store2.list_keys()[0]["name"] == "Renamed"

        # Delete -> has_any_keys becomes False again
        assert store2.delete_key(created["id"]) is True
        assert store2.has_any_keys() is False
        store2.close()

    def test_sliding_window_rate_limiter_and_log_pruning(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GENIE_GATEWAY_DB_PATH", str(tmp_path / "rl.db"))
        store = GatewayStore()
        assert store.check_rate_limit("k1", 2)[0] is True
        assert store.check_rate_limit("k1", 2)[0] is True
        allowed, retry = store.check_rate_limit("k1", 2)
        assert allowed is False
        assert retry >= 1

        # Verify log pruning respects log_max_rows
        store.update_settings(log_max_rows=50)
        for idx in range(65):
            store.record_request(
                source="api",
                endpoint="/v1/tts",
                status_code=200,
                voice_id="demo_v5",
                char_count=idx,
            )
        # Trigger prune via update_settings
        store.update_settings(log_max_rows=50)
        res = store.list_logs(limit=100)
        assert res["total"] == 50
        store.close()

    def test_scan_local_character_models_detects_v2_v2pp_v4_v5(self, tmp_path):
        root = tmp_path / "CharacterModels"
        _touch_v2_dir(root / "char_v2", with_prompt_encoder=False)
        _touch_v2_dir(root / "char_v2pp", with_prompt_encoder=True)
        _touch_v5_dir(root / "char_v4", model_type="v4")
        _touch_v5_dir(root / "nested" / "char_v5t" / "tts_models", model_type="v5turbo")
        _touch_v2_dir(root / "v2ProPlus" / "azurlane-ja" / "tts_models", with_prompt_encoder=True)
        _touch_v2_dir(root / "v2ProPlus" / "azurlane-zh" / "tts_models", with_prompt_encoder=True)
        (root / "not_a_model").mkdir(parents=True)

        found = scan_local_character_models(str(root))
        by_type = {item["model_type"]: item for item in found}
        by_slug = {item["suggested_voice_id"]: item for item in found}
        assert set(by_type.keys()) == {"v2", "v2ProPlus", "v4", "v5turbo"}
        assert by_type["v2"]["sample_rate"] == 32000
        assert by_type["v2ProPlus"]["sample_rate"] == 32000
        assert by_type["v4"]["sample_rate"] == 48000
        assert by_type["v5turbo"]["sample_rate"] == 48000
        # Nested version buckets like v2ProPlus/<name>/tts_models must use the leaf folder name
        assert "char_v5t" in by_slug
        assert "azurlane-ja" in by_slug
        assert "azurlane-zh" in by_slug
        assert "v2proplus" not in by_slug


# ---------------------------------------------------------------------------
# 2. Web Gateway API, Dual-Mode Auth, Key Enforcement, Guest Limits & WebUI
# ---------------------------------------------------------------------------

class TestWebGatewayEndpointsAndUI:
    def test_webui_static_assets_and_zero_cdn(self, gw_env):
        client, _, _ = gw_env
        for path in ("/", "/playground"):
            r = client.get(path)
            assert r.status_code == 200
            assert "Genie-TTS API Playground" in r.text
            assert "/webui/app.js" in r.text
            assert "cdn." not in r.text.lower()
            assert "unpkg.com" not in r.text.lower()

        for asset in (
            "/webui/styles.css",
            "/webui/icons.js",
            "/webui/app.js",
            "/webui/api.js",
            "/webui/i18n.js",
            "/webui/views/studio.js",
            "/webui/views/models.js",
            "/webui/views/keys.js",
            "/webui/views/ops.js",
        ):
            r = client.get(asset)
            assert r.status_code == 200, f"Missing WebUI asset {asset}"
            assert len(r.text) > 100

    def test_local_open_mode_key_crud_and_v1_enforcement_with_logging(self, gw_env):
        client, _, _ = gw_env

        # Unprotected local mode: GENIE_ADMIN_PASSWORD is not set
        st = client.get("/gateway/auth/state").json()
        assert st["admin_protected"] is False
        assert st["is_admin"] is True
        assert st["auth_enabled"] is False

        # Create a DB key with rpm_limit=3 directly in local open mode
        c_resp = client.post("/gateway/admin/keys", json={"name": "SillyTavern", "rpm_limit": 3})
        assert c_resp.status_code == 200
        key_obj = c_resp.json()["key"]
        raw_key = key_obj["key_value"]
        assert raw_key.startswith("sk-genie-")

        # Creating a DB key automatically enables /v1/* auth! (1st call of 3)
        assert client.get("/v1/status").status_code == 401
        assert client.get("/v1/status", headers={"Authorization": f"Bearer {raw_key}"}).status_code == 200

        # Call /v1/tts twice with the DB key (calls 2 & 3 of 3) -> succeeds, 4th call hits 429 with Retry-After
        payload = {"voice": "demo_v5", "text": "你好网关", "response_format": "wav"}
        r1 = client.post("/v1/tts", json=payload, headers={"Authorization": f"Bearer {raw_key}"})
        assert r1.status_code == 200
        r2 = client.post("/v1/tts", json=payload, headers={"X-API-Key": raw_key})
        assert r2.status_code == 200
        r3 = client.post("/v1/tts", json=payload, headers={"Authorization": f"Bearer {raw_key}"})
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers

        # Key usage counters & request logs updated accurately
        keys_list = client.get("/gateway/admin/keys").json()["keys"]
        assert keys_list[0]["request_count"] == 2
        assert keys_list[0]["char_count"] == 8
        assert keys_list[0]["key_value"] == raw_key  # Retrievable for admin reveal/copy

        logs = client.get("/gateway/admin/logs").json()
        assert logs["total"] >= 3
        assert any(row["status_code"] == 429 for row in logs["logs"])
        assert any(row["status_code"] == 200 and row["voice_id"] == "demo_v5" for row in logs["logs"])

        # Disabling the sole key MUST NOT reopen /v1/* publicly
        client.patch(f"/gateway/admin/keys/{key_obj['id']}", json={"enabled": False})
        assert client.get("/v1/status", headers={"Authorization": f"Bearer {raw_key}"}).status_code == 401
        assert client.get("/v1/status").status_code == 401

        # Deleting the sole key reopens /v1/* when no env keys exist
        assert client.delete(f"/gateway/admin/keys/{key_obj['id']}").status_code == 200
        assert client.get("/v1/status").status_code == 200

    def test_protected_admin_cookie_and_guest_limits_and_path_sanitization(self, gw_env, monkeypatch):
        client, tmp_path, _ = gw_env
        _touch_v5_dir(tmp_path / "CharacterModels" / "local_v5", model_type="v5turbo")
        monkeypatch.setenv("GENIE_ADMIN_PASSWORD", "super-secret-admin")

        # 1. Unauthenticated guest checks state & admin walls
        st = client.get("/gateway/auth/state").json()
        assert st["admin_protected"] is True
        assert st["is_admin"] is False
        assert client.get("/gateway/admin/keys").status_code == 401
        assert client.get("/gateway/admin/overview").status_code == 401
        assert client.get("/gateway/admin/logs").status_code == 401

        # 2. Public model catalog MUST include discovered local model yet NEVER leak server filesystem paths!
        pub_models = client.get("/gateway/public/models").json()["models"]
        by_id = {m["voice_id"]: m for m in pub_models}
        assert "demo_v5" in by_id
        assert "local_v5" in by_id
        assert by_id["local_v5"]["model_type"] == "v5turbo"
        assert by_id["local_v5"]["sample_rate"] == 48000
        for m in pub_models:
            assert "model_dir" not in m
            for r in m["references"]:
                assert "audio_path" not in r
                assert r["audio_url"].startswith("/gateway/public/references/")

        # Safe reference audio preview works
        ref_audio_resp = client.get("/gateway/public/references/demo_v5/default/audio")
        assert ref_audio_resp.status_code == 200
        assert len(ref_audio_resp.content) > 100

        # 3. Guest synthesis works within limits and enforces max_chars + per-IP RPM
        gateway_store.update_settings(allow_guest_playground=True, guest_rpm_limit=1, guest_max_chars=10)
        too_long = client.post("/gateway/public/tts", json={"voice": "demo_v5", "text": "这是一段超过十个字符的测试文本"})
        assert too_long.status_code == 400

        ok_guest = client.post("/gateway/public/tts", json={"voice": "demo_v5", "text": "短句测试", "response_format": "wav"})
        assert ok_guest.status_code == 200
        assert ok_guest.headers["X-Audio-Sample-Rate"] == "48000"

        rl_guest = client.post("/gateway/public/tts", json={"voice": "demo_v5", "text": "再次尝试", "response_format": "wav"})
        assert rl_guest.status_code == 429
        assert "Retry-After" in rl_guest.headers

        # 4. Wrong admin password rejected; correct password sets HttpOnly cookie and unlocks admin routes
        bad_login = client.post("/gateway/auth/login", json={"password": "wrong"})
        assert bad_login.status_code == 401

        good_login = client.post("/gateway/auth/login", json={"password": "super-secret-admin"})
        assert good_login.status_code == 200
        assert client.get("/gateway/auth/state").json()["is_admin"] is True

        # Admin overview, settings update & memory trim all work with cookie
        ov = client.get("/gateway/admin/overview")
        assert ov.status_code == 200
        assert ov.json()["usage"]["today_requests"] >= 2

        trim = client.post("/gateway/admin/system/trim", json={"evict_characters": False, "evict_shared": True})
        assert trim.status_code == 200

        # Disable guest trial -> logged-out guest gets 403!
        upd = client.patch("/gateway/admin/settings", json={"allow_guest_playground": False})
        assert upd.status_code == 200
        client.post("/gateway/auth/logout")
        assert client.get("/gateway/auth/state").json()["is_admin"] is False

        blocked = client.post("/gateway/public/tts", json={"voice": "demo_v5", "text": "你好"})
        assert blocked.status_code == 403
