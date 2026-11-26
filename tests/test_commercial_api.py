import base64
import io
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

# Ensure test_issue_fixes initializes dummy GenieData before importing genie_tts
import test_issue_fixes  # noqa: F401

from genie_tts import Internal, Server  # noqa: E402
from genie_tts.API import AudioCodec, SynthesisEngine, VoiceRegistry  # noqa: E402
from genie_tts.API.VoiceRegistry import voice_registry  # noqa: E402
from genie_tts.ModelManager import GSVModel, model_manager  # noqa: E402


def _make_sine_wav_bytes(duration_s: float = 0.25, sr: int = 32000, freq: float = 440.0) -> bytes:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave_f32 = (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return AudioCodec.encode_audio(wave_f32, fmt="wav", sample_rate=sr)


class _DummyRef:
    def __init__(self, prompt_wav: str, prompt_text: str, language: str):
        self.wav = prompt_wav
        self.text = prompt_text
        self.language = language


def _fake_gsv_model(language: str = "Chinese") -> GSVModel:
    dummy = SimpleNamespace()
    return GSVModel(
        LANGUAGE=language,
        T2S_ENCODER=dummy,
        T2S_FIRST_STAGE_DECODER=dummy,
        T2S_STAGE_DECODER=dummy,
        VITS=dummy,
        PROMPT_ENCODER=None,
        PROMPT_ENCODER_PATH=None,
    )


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    """Isolated FastAPI test environment with deterministic mock synthesis producing real 32kHz waveforms."""
    Internal._reference_audios.clear()
    model_manager.remove_all_character()
    voice_registry.clear()
    monkeypatch.delenv("GENIE_API_KEY", raising=False)
    monkeypatch.delenv("GENIE_API_KEYS", raising=False)
    monkeypatch.delenv("GENIE_DEFAULT_VOICE", raising=False)
    monkeypatch.delenv("GENIE_AUTO_LOAD_PREDEFINED", raising=False)
    monkeypatch.delenv("GENIE_PRELOAD_CHARACTERS", raising=False)
    monkeypatch.setenv("GENIE_UPLOADED_REFS_DIR", str(tmp_path / "uploaded_refs"))

    ref_wav = tmp_path / "mika_normal.wav"
    ref_wav.write_bytes(_make_sine_wav_bytes(0.2))
    happy_wav = tmp_path / "mika_happy.wav"
    happy_wav.write_bytes(_make_sine_wav_bytes(0.2, freq=660.0))

    # Populate two loaded voices (mika + feibi)
    fake_models = {
        "mika": _fake_gsv_model("Japanese"),
        "feibi": _fake_gsv_model("Chinese"),
    }
    model_manager.character_model_paths["mika"] = str(tmp_path / "mika" / "tts_models")
    model_manager.character_to_language["mika"] = "Japanese"
    model_manager.character_model_paths["feibi"] = str(tmp_path / "feibi" / "tts_models")
    model_manager.character_to_language["feibi"] = "Chinese"

    orig_get = model_manager.get
    monkeypatch.setattr(model_manager, "get", lambda name: fake_models.get(name.lower()))
    monkeypatch.setattr(SynthesisEngine, "ReferenceAudio", _DummyRef)
    monkeypatch.setattr(VoiceRegistry, "ReferenceAudio", _DummyRef)
    monkeypatch.setattr(Internal, "ReferenceAudio", _DummyRef)

    calls = []

    def fake_tts(text, prompt_audio, encoder, first_stage_decoder, stage_decoder, vocoder, prompt_encoder, language):
        calls.append({"text": text, "wav": prompt_audio.wav, "ref_text": prompt_audio.text, "language": language})
        # Deterministic 0.25s sine wave at 32kHz (8000 samples)
        t = np.linspace(0.0, 0.25, 8000, endpoint=False, dtype=np.float32)
        return (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    monkeypatch.setattr(SynthesisEngine.tts_client, "tts", fake_tts)

    # Register default + emotion preset for mika, and default for feibi
    voice_registry.register_reference(
        voice_id="mika",
        reference_id="default",
        audio_path=str(ref_wav),
        audio_text="normal prompt",
        language="jp",
        set_as_default=True,
    )
    voice_registry.register_reference(
        voice_id="mika",
        reference_id="happy",
        audio_path=str(happy_wav),
        audio_text="happy prompt",
        language="jp",
        set_as_default=False,
    )
    voice_registry.register_reference(
        voice_id="feibi",
        reference_id="default",
        audio_path=str(ref_wav),
        audio_text="中文参考音频",
        language="zh",
        set_as_default=True,
    )

    client = TestClient(Server.app)
    yield SimpleNamespace(
        client=client,
        tmp_path=tmp_path,
        ref_wav=ref_wav,
        happy_wav=happy_wav,
        calls=calls,
        fake_models=fake_models,
    )

    monkeypatch.setattr(model_manager, "get", orig_get)
    Internal._reference_audios.clear()
    model_manager.remove_all_character()
    voice_registry.clear()


class TestAudioCodec:
    def test_encode_all_supported_formats_and_wsola_speed(self):
        t = np.linspace(0.0, 0.5, 16000, endpoint=False, dtype=np.float32)
        sine = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        # WSOLA speed up & slow down preserve bounded amplitude and adjust length
        fast = AudioCodec.time_stretch_wsola(sine, speed=1.5, sample_rate=32000)
        slow = AudioCodec.time_stretch_wsola(sine, speed=0.75, sample_rate=32000)
        assert abs(fast.size - int(sine.size / 1.5)) < 2048
        assert abs(slow.size - int(sine.size / 0.75)) < 2048
        assert np.max(np.abs(fast)) <= 1.0
        assert np.max(np.abs(slow)) <= 1.0

        # WAV
        wav_bytes = AudioCodec.encode_audio(sine, fmt="wav", sample_rate=32000)
        assert wav_bytes.startswith(b"RIFF")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getframerate() == 32000
            assert wf.getnchannels() == 1
            assert wf.getnframes() == 16000

        # MP3 / FLAC / OGG / OPUS / PCM
        mp3_bytes = AudioCodec.encode_audio(sine, fmt="mp3", sample_rate=32000)
        assert len(mp3_bytes) > 100
        flac_bytes = AudioCodec.encode_audio(sine, fmt="flac", sample_rate=32000)
        assert flac_bytes.startswith(b"fLaC")
        ogg_bytes = AudioCodec.encode_audio(sine, fmt="ogg", sample_rate=32000)
        assert ogg_bytes.startswith(b"OggS")
        opus_sr = AudioCodec.resolve_sample_rate("opus", None)
        assert opus_sr == 24000
        sine_24k = AudioCodec.postprocess_audio(sine, target_sample_rate=24000)
        opus_bytes = AudioCodec.encode_audio(sine_24k, fmt="opus", sample_rate=24000)
        assert opus_bytes.startswith(b"OggS")
        pcm_bytes = AudioCodec.encode_audio(sine, fmt="pcm", sample_rate=32000)
        assert len(pcm_bytes) == 16000 * 2


class TestOpenAICompatibleAPI:
    def test_models_listing_and_detail(self, api_env):
        resp = api_env.client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        ids = [m["id"] for m in data["data"]]
        assert {"genie-tts", "tts-1", "tts-1-hd", "mika", "feibi"}.issubset(set(ids))

        detail = api_env.client.get("/v1/models/tts-1")
        assert detail.status_code == 200
        assert detail.json()["id"] == "tts-1"

        missing = api_env.client.get("/v1/models/does-not-exist")
        assert missing.status_code == 404
        assert "error" in missing.json() and "detail" in missing.json()

    @pytest.mark.parametrize(
        "fmt,expected_mime,magic",
        [
            ("mp3", "audio/mpeg", None),
            ("wav", "audio/wav", b"RIFF"),
            ("flac", "audio/flac", b"fLaC"),
            ("ogg", "audio/ogg", b"OggS"),
            ("opus", "audio/ogg; codecs=opus", b"OggS"),
            ("pcm", "audio/pcm", None),
        ],
    )
    def test_openai_speech_all_formats_and_headers(self, api_env, fmt, expected_mime, magic):
        resp = api_env.client.post(
            "/v1/audio/speech",
            json={
                "model": "tts-1",
                "voice": "mika:happy",
                "input": "Hello world!",
                "response_format": fmt,
                "speed": 1.25,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(expected_mime.split(";")[0])
        assert resp.headers["x-audio-format"] == fmt
        assert resp.headers["x-voice-id"] == "mika"
        assert resp.headers["x-reference-id"] == "happy"
        assert int(resp.headers["x-audio-duration-ms"]) > 0
        assert "x-request-id" in resp.headers
        assert len(resp.content) > 0
        if magic is not None:
            assert resp.content.startswith(magic)
        assert api_env.calls[-1]["ref_text"] == "happy prompt"

    def test_openai_voice_alias_fallback_via_default_voice(self, api_env, monkeypatch):
        monkeypatch.setenv("GENIE_DEFAULT_VOICE", "feibi")
        resp = api_env.client.post(
            "/v1/audio/speech",
            json={"model": "tts-1", "voice": "alloy", "input": "测试默认音色映射", "response_format": "wav"},
        )
        assert resp.status_code == 200
        assert resp.headers["x-voice-id"] == "feibi"
        assert resp.content.startswith(b"RIFF")

    def test_openai_streaming_wav_and_mp3_and_pcm(self, api_env):
        # Streaming WAV starts with 44-byte RIFF header + PCM frames for 2 split sentences
        resp_wav = api_env.client.post(
            "/v1/audio/speech",
            json={
                "model": "genie-tts",
                "voice": "feibi",
                "input": "第一句话用来测试流式切分。第二句话也要正常输出！",
                "response_format": "wav",
                "stream": True,
                "split_sentence": True,
            },
        )
        assert resp_wav.status_code == 200
        assert resp_wav.content[:4] == b"RIFF"
        assert resp_wav.content[8:12] == b"WAVE"
        # 44-byte streaming header + 2 sentences * 8000 samples * 2 bytes
        assert len(resp_wav.content) == 44 + 2 * 8000 * 2

        resp_mp3 = api_env.client.post(
            "/v1/audio/speech",
            json={
                "model": "genie-tts",
                "voice": "feibi",
                "input": "第一句。第二句。",
                "response_format": "mp3",
                "stream": True,
            },
        )
        assert resp_mp3.status_code == 200
        assert len(resp_mp3.content) > 200


class TestVendorTTSAndBatchAndAsyncTasks:
    def test_vendor_tts_json_base64_and_get_and_inline_base64_ref(self, api_env):
        # 1. JSON + Base64 return type with custom sample rate & pause
        resp = api_env.client.post(
            "/v1/tts",
            json={
                "voice": "feibi",
                "text": "你好世界。欢迎光临！",
                "response_format": "wav",
                "return_type": "json",
                "sample_rate": 16000,
                "pause_ms": 100,
                "normalize": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["format"] == "wav"
        assert body["sample_rate"] == 16000
        assert body["sentences"] == 2
        assert body["duration_ms"] >= 550  # 250ms + 100ms pause + 250ms
        decoded = base64.b64decode(body["audio_base64"])
        with wave.open(io.BytesIO(decoded), "rb") as wf:
            assert wf.getframerate() == 16000

        # 2. Browser-friendly GET /v1/tts
        get_resp = api_env.client.get(
            "/v1/tts",
            params={"voice": "mika", "text": "Hello GET!", "format": "wav", "speed": "1.1"},
        )
        assert get_resp.status_code == 200
        assert get_resp.content.startswith(b"RIFF")

        # 3. Per-request zero-shot inline base64 reference audio
        inline_b64 = base64.b64encode(_make_sine_wav_bytes(0.15, freq=520.0)).decode("ascii")
        clone_resp = api_env.client.post(
            "/v1/tts",
            json={
                "voice": "feibi",
                "text": "零样本克隆测试",
                "response_format": "wav",
                "reference_audio_base64": f"data:audio/wav;base64,{inline_b64}",
                "reference_audio_text": "临时参考文本",
                "reference_audio_language": "zh",
            },
        )
        assert clone_resp.status_code == 200
        assert clone_resp.headers["x-reference-id"] == "inline"
        assert api_env.calls[-1]["ref_text"] == "临时参考文本"

    def test_batch_tts_unmerged_and_merged_multi_speaker_dialogue(self, api_env):
        # Unmerged JSON array
        resp = api_env.client.post(
            "/v1/tts/batch",
            json={
                "default_voice": "mika",
                "response_format": "wav",
                "merge": False,
                "items": [
                    {"text": "Line one"},
                    {"text": "Line two", "voice": "feibi"},
                ],
            },
        )
        assert resp.status_code == 200
        j = resp.json()
        assert j["merged"] is False
        assert len(j["items"]) == 2
        assert j["items"][0]["voice_id"] == "mika"
        assert j["items"][1]["voice_id"] == "feibi"
        assert base64.b64decode(j["items"][0]["audio_base64"]).startswith(b"RIFF")

        # Merged multi-voice dialogue with timestamps
        merged_resp = api_env.client.post(
            "/v1/tts/batch",
            json={
                "response_format": "wav",
                "merge": True,
                "return_type": "json",
                "items": [
                    {"voice": "mika:happy", "text": "Hello!", "pause_after_ms": 200},
                    {"voice": "feibi", "text": "你好！", "pause_after_ms": 0},
                ],
            },
        )
        assert merged_resp.status_code == 200
        mj = merged_resp.json()
        assert mj["merged"] is True
        assert mj["items"][0]["start_ms"] == 0
        assert mj["items"][0]["end_ms"] == 250
        assert mj["items"][1]["start_ms"] == 450  # 250ms + 200ms pause
        assert mj["total_duration_ms"] == 700
        merged_audio = base64.b64decode(mj["audio_base64"])
        assert merged_audio.startswith(b"RIFF")

        # Merged binary response
        merged_bin = api_env.client.post(
            "/v1/tts/batch",
            json={
                "response_format": "mp3",
                "merge": True,
                "return_type": "binary",
                "items": [
                    {"voice": "mika", "text": "Part A", "pause_after_ms": 100},
                    {"voice": "feibi", "text": "Part B"},
                ],
            },
        )
        assert merged_bin.status_code == 200
        assert merged_bin.headers["content-type"].startswith("audio/mpeg")
        assert len(merged_bin.content) > 200

    def test_async_tts_task_lifecycle_submit_poll_download_delete(self, api_env):
        submit = api_env.client.post(
            "/v1/tasks/tts",
            json={
                "voice": "feibi",
                "text": "长文本第一句测试。长文本第二句测试。",
                "response_format": "wav",
                "sample_rate": 24000,
            },
        )
        assert submit.status_code == 202
        task = submit.json()
        task_id = task["task_id"]
        assert task_id.startswith("tts_")

        # Poll until completed (should finish in <0.2s with mock tts)
        final_state = None
        for _ in range(50):
            r = api_env.client.get(f"/v1/tasks/{task_id}")
            assert r.status_code == 200
            final_state = r.json()
            if final_state["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        assert final_state is not None
        assert final_state["status"] == "completed"
        assert final_state["progress"] == 1.0
        assert final_state["audio_url"] == f"/v1/tasks/{task_id}/audio"
        assert final_state["duration_ms"] == 500

        # List tasks includes our task
        listing = api_env.client.get("/v1/tasks")
        assert listing.status_code == 200
        assert any(t["task_id"] == task_id for t in listing.json()["tasks"])

        # Download audio
        dl = api_env.client.get(f"/v1/tasks/{task_id}/audio")
        assert dl.status_code == 200
        assert dl.content.startswith(b"RIFF")
        with wave.open(io.BytesIO(dl.content), "rb") as wf:
            assert wf.getframerate() == 24000

        # Delete completed task
        rm = api_env.client.delete(f"/v1/tasks/{task_id}")
        assert rm.status_code == 200
        assert rm.json()["action"] == "deleted"
        assert api_env.client.get(f"/v1/tasks/{task_id}").status_code == 404


class TestVoiceManagementAndUploadsAndAuth:
    def test_voices_listing_detail_and_base64_and_multipart_reference_upload(self, api_env):
        # List all voices (loaded + predefined catalog)
        r = api_env.client.get("/v1/voices")
        assert r.status_code == 200
        voices = {v["voice_id"]: v for v in r.json()["voices"]}
        assert "mika" in voices and voices["mika"]["loaded"] is True
        assert "thirtyseven" in voices and voices["thirtyseven"]["predefined"] is True

        # Filter loaded_only + language
        zh_loaded = api_env.client.get("/v1/voices", params={"loaded_only": "true", "language": "zh"})
        assert zh_loaded.status_code == 200
        assert [v["voice_id"] for v in zh_loaded.json()["voices"]] == ["feibi"]

        # Register preset via Base64 JSON
        b64_audio = base64.b64encode(_make_sine_wav_bytes(0.15, freq=330.0)).decode("ascii")
        reg = api_env.client.post(
            "/v1/voices/feibi/references",
            json={
                "reference_id": "calm",
                "audio_base64": b64_audio,
                "audio_format": "wav",
                "audio_text": "平静参考文本",
                "set_as_default": False,
            },
        )
        assert reg.status_code == 200
        assert reg.json()["reference"]["reference_id"] == "calm"

        # Register preset via multipart/form-data file upload
        wav_bytes = _make_sine_wav_bytes(0.15, freq=880.0)
        up = api_env.client.post(
            "/v1/voices/feibi/references/upload",
            files={"file": ("excited.wav", wav_bytes, "audio/wav")},
            data={"reference_id": "excited", "audio_text": "开心参考文本", "set_as_default": "false"},
        )
        assert up.status_code == 200
        assert up.json()["reference"]["reference_id"] == "excited"

        # Synthesize using the uploaded multipart preset
        synth = api_env.client.post(
            "/v1/tts",
            json={"voice": "feibi:excited", "text": "测试上传的预设！", "response_format": "wav"},
        )
        assert synth.status_code == 200
        assert synth.headers["x-reference-id"] == "excited"
        assert api_env.calls[-1]["ref_text"] == "开心参考文本"

        # Delete preset
        d = api_env.client.delete("/v1/voices/feibi/references/excited")
        assert d.status_code == 200
        refs_after = api_env.client.get("/v1/voices/feibi/references").json()["references"]
        assert all(x["reference_id"] != "excited" for x in refs_after)

        # RESTful voice unload
        unload = api_env.client.delete("/v1/voices/feibi")
        assert unload.status_code == 200
        assert "feibi" not in model_manager.character_model_paths

    def test_optional_api_key_authentication(self, api_env, monkeypatch):
        monkeypatch.setenv("GENIE_API_KEY", "secret-token-123")

        # /health and / (playground) remain accessible for k8s/docker probes & UI
        assert api_env.client.get("/health").status_code == 200
        assert api_env.client.get("/").status_code == 200

        # Protected endpoints reject missing or wrong API keys with 401 + structured error
        unauth = api_env.client.get("/v1/voices")
        assert unauth.status_code == 401
        assert unauth.json()["error"]["type"] == "authentication_error"

        wrong = api_env.client.get("/v1/voices", headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401

        # All 3 standard credential transports succeed
        assert api_env.client.get("/v1/voices", headers={"Authorization": "Bearer secret-token-123"}).status_code == 200
        assert api_env.client.get("/v1/voices", headers={"X-API-Key": "secret-token-123"}).status_code == 200
        assert api_env.client.get("/v1/voices", params={"api_key": "secret-token-123"}).status_code == 200

    def test_status_metrics_playground_and_legacy_response_format_extension(self, api_env):
        # Built-in playground HTML
        pg = api_env.client.get("/playground")
        assert pg.status_code == 200
        assert "Genie-TTS API Playground" in pg.text

        # Status & metrics
        st = api_env.client.get("/v1/status")
        assert st.status_code == 200
        sd = st.json()
        assert sd["status"] == "ok"
        assert "cpu_optimization" in sd
        assert "mp3" in sd["supported_formats"]

        # Legacy /tts with explicit response_format="wav" returns proper RIFF WAV
        leg = api_env.client.post(
            "/tts",
            json={"character_name": "mika", "text": "Legacy upgraded!", "response_format": "wav"},
        )
        assert leg.status_code == 200
        assert leg.content.startswith(b"RIFF")

        metrics = api_env.client.get("/v1/metrics").json()
        assert metrics["completed_requests"] >= 1
        assert metrics["total_audio_duration_ms"] >= 250


class TestWebSocketStreamingTTS:
    def test_websocket_incremental_llm_streaming_and_auth(self, api_env, monkeypatch):
        # Test incremental LLM token streaming with sentence boundary auto-flush
        with api_env.client.websocket_connect("/v1/tts/ws?voice=feibi&format=pcm") as ws:
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"

            ws.send_json({"type": "text", "text": "你好，这是"})
            ws.send_json({"type": "text", "text": "流式第一句。还有最后"})
            # First complete sentence should immediately stream back
            ev1 = ws.receive_json()
            assert ev1["type"] == "sentence_start"
            assert "流式第一句" in ev1["text"]
            audio1 = ws.receive_bytes()
            assert len(audio1) == 8000 * 2  # 0.25s 16-bit mono PCM
            ev2 = ws.receive_json()
            assert ev2["type"] == "sentence_end"
            assert ev2["duration_ms"] == 250

            # End flushes remaining buffered fragment ("还有最后")
            ws.send_json({"type": "end"})
            ev3 = ws.receive_json()
            assert ev3["type"] == "sentence_start"
            assert "还有最后" in ev3["text"]
            audio2 = ws.receive_bytes()
            assert len(audio2) == 8000 * 2
            ev4 = ws.receive_json()
            assert ev4["type"] == "sentence_end"
            done = ws.receive_json()
            assert done["type"] == "done"
            assert done["sentences"] == 2
            assert done["total_duration_ms"] == 500

        # WebSocket auth check when GENIE_API_KEY is enabled
        monkeypatch.setenv("GENIE_API_KEY", "ws-secret")
        with pytest.raises(Exception):
            with api_env.client.websocket_connect("/v1/tts/ws?voice=feibi&format=pcm") as ws:
                ws.receive_json()

        with api_env.client.websocket_connect("/v1/tts/ws?voice=feibi&format=pcm&api_key=ws-secret") as ws:
            ws.send_json({"type": "text", "text": "鉴权通过！", "end": True})
            assert ws.receive_json()["type"] == "sentence_start"
            assert len(ws.receive_bytes()) == 8000 * 2
            assert ws.receive_json()["type"] == "sentence_end"
            assert ws.receive_json()["type"] == "done"
