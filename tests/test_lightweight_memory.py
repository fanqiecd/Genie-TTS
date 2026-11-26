"""Tests for lightweight server footprint, low-memory runtime profiles, and RAM reclamation."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

# Ensure dummy GenieData is initialized before genie_tts imports
import test_issue_fixes  # noqa: F401

from genie_tts import GetPhonesAndBert, Server  # noqa: E402
from genie_tts.API.SynthesisEngine import SynthesisResult  # noqa: E402
from genie_tts.API.TaskManager import TaskManager  # noqa: E402
from genie_tts.Audio.ReferenceAudio import ReferenceAudio  # noqa: E402
from genie_tts.Core import ModelOptimizer, Resources  # noqa: E402
from genie_tts.G2P.English import WordSegment  # noqa: E402
from genie_tts.ModelManager import ModelManager, load_session_with_fp16_conversion, model_manager  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
VITS_V2PP_ONNX = REPO_ROOT / "src" / "genie_tts" / "Data" / "v2ProPlus" / "Models" / "vits_fp32.onnx"
STAGE_ONNX = REPO_ROOT / "src" / "genie_tts" / "Data" / "v2" / "Models" / "t2s_stage_decoder_fp32.onnx"


def _make_synthetic_fp16_array(onnx_path: Path, seed: int = 11, scale: float = 0.03) -> np.ndarray:
    m = onnx.load(str(onnx_path), load_external_data=False)
    max_end = 0
    for t in m.graph.initializer:
        if t.data_location == TensorProto.EXTERNAL:
            off = ln = 0
            for e in t.external_data:
                if e.key == "offset":
                    off = int(e.value)
                elif e.key == "length":
                    ln = int(e.value)
            max_end = max(max_end, off + ln)
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(max_end // 4).astype(np.float32) * scale + 0.002).astype(np.float16)


class TestMemoryProfilesAndSessionOptions:
    def test_memory_profiles_and_individual_overrides(self, monkeypatch):
        for key in (
            "GENIE_MEMORY_PROFILE",
            "GENIE_LOW_MEMORY",
            "GENIE_ORT_CPU_MEM_ARENA",
            "GENIE_ORT_MEM_PATTERN",
            "GENIE_ORT_ARENA_SHRINKAGE",
            "GENIE_RELEASE_AUX_MODELS",
            "GENIE_IDLE_UNLOAD_SECONDS",
            "Max_Cached_Character_Models",
            "Max_Cached_Reference_Audio",
            "GENIE_ROBERTA_PRECISION",
            "GENIE_AUX_PRECISION",
        ):
            monkeypatch.delenv(key, raising=False)

        # Default balanced profile
        assert ModelOptimizer.get_memory_profile() == ModelOptimizer.MEMORY_PROFILE_BALANCED
        assert ModelOptimizer.should_use_cpu_mem_arena() is True
        assert ModelOptimizer.should_use_mem_pattern() is True
        assert ModelOptimizer.should_shrink_arena("vits") is True
        assert ModelOptimizer.should_shrink_arena("t2s_stage") is False
        assert ModelOptimizer.should_release_aux_models() is False
        assert ModelOptimizer.get_idle_unload_seconds() == 0
        assert ModelOptimizer.get_max_cached_character_models() == 3
        assert ModelOptimizer.get_max_cached_reference_audio() == 10
        assert ModelOptimizer.get_aux_model_precision("roberta") == ModelOptimizer.T2S_PRECISION_FP32

        # Low-memory profile via shorthand GENIE_LOW_MEMORY=1
        monkeypatch.setenv("GENIE_LOW_MEMORY", "1")
        assert ModelOptimizer.get_memory_profile() == ModelOptimizer.MEMORY_PROFILE_LOW
        assert ModelOptimizer.should_use_cpu_mem_arena() is False
        assert ModelOptimizer.should_use_mem_pattern() is False
        assert ModelOptimizer.should_release_aux_models() is True
        assert ModelOptimizer.get_idle_unload_seconds() == 300
        assert ModelOptimizer.get_max_cached_character_models() == 1
        assert ModelOptimizer.get_max_cached_reference_audio() == 4
        assert ModelOptimizer.get_aux_model_precision("roberta") == ModelOptimizer.T2S_PRECISION_INT8

        so_low = ModelOptimizer.create_cpu_session_options("vits")
        assert so_low.enable_cpu_mem_arena is False
        assert so_low.enable_mem_pattern is False

        # Performance profile
        monkeypatch.setenv("GENIE_MEMORY_PROFILE", "performance")
        assert ModelOptimizer.get_memory_profile() == ModelOptimizer.MEMORY_PROFILE_PERFORMANCE
        assert ModelOptimizer.should_use_cpu_mem_arena() is True
        assert ModelOptimizer.should_shrink_arena("vits") is False

        # Explicit knob override takes precedence over profile
        monkeypatch.setenv("GENIE_MEMORY_PROFILE", "low")
        monkeypatch.setenv("GENIE_IDLE_UNLOAD_SECONDS", "90")
        monkeypatch.setenv("GENIE_ORT_CPU_MEM_ARENA", "1")
        assert ModelOptimizer.get_idle_unload_seconds() == 90
        assert ModelOptimizer.should_use_cpu_mem_arena() is True

    def test_process_memory_and_trim_helpers(self):
        mem = ModelOptimizer.get_process_memory_mb()
        assert "rss_mb" in mem and "peak_rss_mb" in mem
        assert mem["rss_mb"] is None or mem["rss_mb"] > 0.0
        # Must never raise on any OS
        res = ModelOptimizer.trim_process_memory()
        assert isinstance(res, bool)


class TestZeroCopyExternalInitializersAndAuxInt8:
    def test_vits_external_initializers_keep_proto_tiny_and_exact(self, tmp_path):
        fp16_arr = _make_synthetic_fp16_array(VITS_V2PP_ONNX, seed=31, scale=0.04)
        bin_path = tmp_path / "vits_fp16.bin"
        fp16_arr.tofile(str(bin_path))

        # Build skeleton proto + external initializers dict
        ext_inits = {}
        proto_ext, folded = ModelOptimizer.fold_vits_weight_norm_proto(
            onnx.load(str(VITS_V2PP_ONNX), load_external_data=False),
            fp16_arr=fp16_arr,
            external_initializers=ext_inits,
        )
        assert folded == 131
        assert len(ext_inits) > 50
        # Skeleton protobuf stays tiny (<5MB instead of ~237MB)
        skeleton_bytes = proto_ext.SerializeToString()
        assert len(skeleton_bytes) < 5 * 1024 * 1024

        # Compare inference output against embedded protobuf baseline
        proto_emb, _ = ModelOptimizer.fold_vits_weight_norm_proto(
            onnx.load(str(VITS_V2PP_ONNX), load_external_data=False),
            fp16_arr=fp16_arr,
        )
        sess_emb = ort.InferenceSession(
            proto_emb.SerializeToString(),
            providers=["CPUExecutionProvider"],
            sess_options=ModelOptimizer.create_cpu_session_options("vits"),
        )
        sess_ext = load_session_with_fp16_conversion(
            str(VITS_V2PP_ONNX),
            str(bin_path),
            ["CPUExecutionProvider"],
            role="vits",
        )
        feed = {
            "text_seq": np.ones((1, 12), dtype=np.int64),
            "pred_semantic": np.ones((1, 1, 16), dtype=np.int64),
            "ge": np.full((1, 1024, 1), 0.05, dtype=np.float32),
            "ge_advanced": np.full((1, 512, 1), 0.05, dtype=np.float32),
        }
        out_emb = sess_emb.run(None, feed)[0]
        out_ext = sess_ext.run(None, feed)[0]
        assert out_emb.shape == out_ext.shape
        assert np.max(np.abs(out_emb - out_ext)) < 1e-6

    def test_generic_linear_int8_quantization_accuracy_and_size(self):
        rng = np.random.default_rng(77)
        w1 = (rng.standard_normal((256, 512)).astype(np.float32) * 0.05)
        b1 = (rng.standard_normal((512,)).astype(np.float32) * 0.01)
        w2 = (rng.standard_normal((256, 512)).astype(np.float32) * 0.05)  # transB=1 -> [512, 256]
        b2 = (rng.standard_normal((256,)).astype(np.float32) * 0.01)

        graph = helper.make_graph(
            nodes=[
                helper.make_node("MatMul", ["x", "w1"], ["mm1"]),
                helper.make_node("Add", ["mm1", "b1"], ["h1"]),
                helper.make_node("Relu", ["h1"], ["r1"]),
                helper.make_node("Gemm", ["r1", "w2", "b2"], ["y"], transB=1),
            ],
            name="aux_mlp",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 256])],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 256])],
            initializer=[
                numpy_helper.from_array(w1, "w1"),
                numpy_helper.from_array(b1, "b1"),
                numpy_helper.from_array(w2, "w2"),
                numpy_helper.from_array(b2, "b2"),
            ],
        )
        orig = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        orig_bytes = orig.SerializeToString()

        quant_proto = onnx.ModelProto()
        quant_proto.CopyFrom(orig)
        quant_proto, q_ops = ModelOptimizer.optimize_generic_linear_int8_proto(quant_proto)
        assert q_ops == 2
        quant_bytes = quant_proto.SerializeToString()
        assert len(orig_bytes) / len(quant_bytes) > 3.0

        s_orig = ort.InferenceSession(orig_bytes, providers=["CPUExecutionProvider"])
        s_quant = ort.InferenceSession(quant_bytes, providers=["CPUExecutionProvider"])
        x = rng.standard_normal((4, 256)).astype(np.float32)
        y_ref = s_orig.run(None, {"x": x})[0]
        y_q = s_quant.run(None, {"x": x})[0]
        cos = float(np.dot(y_ref.ravel(), y_q.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_q) + 1e-12))
        assert cos > 0.999


class TestLifecycleEvictionAndCaches:
    def test_idle_eviction_preserves_registration_and_reloads_transparently(self, monkeypatch):
        mm = ModelManager()
        fake_sessions = {
            "t2s_encoder_fp32.onnx": MagicMock(),
            "t2s_first_stage_decoder_fp32.onnx": MagicMock(),
            "t2s_stage_decoder_fp32.onnx": MagicMock(),
            "vits_fp32.onnx": MagicMock(),
            "prompt_encoder_fp32.onnx": None,
        }
        mm.character_to_model["alice"] = fake_sessions
        mm.character_model_paths["alice"] = "/fake/models/alice"
        mm.character_to_language["alice"] = "Chinese"
        mm._character_last_used["alice"] = 100.0
        mm.cn_hubert = MagicMock()
        mm._shared_last_used["hubert"] = 100.0
        mm.roberta_model = MagicMock()
        mm.roberta_tokenizer = MagicMock()
        mm._shared_last_used["roberta"] = 350.0

        # At t=400 with idle_seconds=200: alice (idle 300s) & hubert evicted, roberta (idle 50s) kept
        evicted = mm.evict_idle_models(idle_seconds=200, now=400.0)
        assert evicted["evicted_characters"] == ["alice"]
        assert evicted["evicted_shared"] == ["cn_hubert"]
        assert mm.cn_hubert is None
        assert mm.roberta_model is not None
        assert "alice" not in mm.character_to_model
        # Registration metadata preserved for transparent reload
        assert mm.has_character("alice") is True
        assert mm.character_model_paths["alice"] == "/fake/models/alice"

        reloaded = []

        def fake_reload(name, model_dir, language):
            reloaded.append((name, model_dir, language))
            mm.character_to_model[name] = fake_sessions
            mm._character_last_used[name] = 405.0
            return True

        monkeypatch.setattr(mm, "load_character", fake_reload)
        got = mm.get("alice")
        assert got is not None
        assert reloaded == [("alice", "/fake/models/alice", "Chinese")]

    def test_release_aux_models_after_reference_audio_extraction(self, tmp_path, monkeypatch):
        import soundfile as sf

        wav_path = tmp_path / "ref.wav"
        sf.write(str(wav_path), np.zeros(32000 * 3, dtype=np.float32), 32000)

        ReferenceAudio.clear_cache()
        monkeypatch.setenv("GENIE_RELEASE_AUX_MODELS", "1")
        monkeypatch.setattr(
            "genie_tts.Audio.ReferenceAudio.get_phones_and_bert",
            lambda text, language: (np.array([[1, 2]], dtype=np.int64), np.zeros((2, 1024), dtype=np.float32)),
        )
        fake_hubert = MagicMock()
        fake_hubert.run.return_value = [np.zeros((1, 768, 10), dtype=np.float32)]
        fake_sv = MagicMock()
        fake_sv.run.return_value = [np.zeros((1, 192), dtype=np.float32)]
        fake_prompt = MagicMock()
        fake_prompt.run.return_value = [
            np.zeros((1, 1024, 1), dtype=np.float32),
            np.zeros((1, 512, 1), dtype=np.float32),
        ]

        monkeypatch.setattr(model_manager, "cn_hubert", fake_hubert)
        monkeypatch.setattr(model_manager, "speaker_verification_model", fake_sv)
        monkeypatch.setattr(model_manager, "load_sv_model", lambda: model_manager.speaker_verification_model is not None)

        ref = ReferenceAudio(str(wav_path), "hello", "English")
        assert ref.ssl_content is not None
        # CN-HuBERT immediately released after ssl_content extraction
        assert model_manager.cn_hubert is None

        ref.update_global_emb(fake_prompt)
        assert ref.global_emb is not None
        # Speaker Verification immediately released after sv_emb extraction
        assert model_manager.speaker_verification_model is None
        ReferenceAudio.clear_cache()

    def test_roberta_enable_toggle_and_fp16_variant(self, monkeypatch):
        monkeypatch.setenv("GENIE_ENABLE_ROBERTA", "0")
        mm = ModelManager()
        assert mm.load_roberta_model() is False

        monkeypatch.setenv("GENIE_ROBERTA_VARIANT", "fp16")
        snap_calls = []
        monkeypatch.setattr(Resources, "snapshot_download", lambda **kw: snap_calls.append(kw))
        Resources.download_roberta_data()
        assert len(snap_calls) == 1
        assert "model_fp16.onnx" in snap_calls[0]["allow_patterns"]

    def test_task_manager_enforces_total_audio_memory_cap(self):
        class _FakeEngine:
            def synthesize(self, **kwargs):
                payload = b"\x01" * (700 * 1024)  # 700 KB per task
                return SynthesisResult(
                    audio_bytes=payload,
                    audio_float=np.zeros(10, dtype=np.float32),
                    response_format="wav",
                    sample_rate=32000,
                    duration_ms=500,
                    synthesis_time_ms=50,
                    rtf=0.1,
                    sentences=1,
                )

        # 1 MB memory cap -> storing 3 x 700 KB tasks must evict older finished tasks
        tm = TaskManager(engine=_FakeEngine(), max_tasks=10, ttl_seconds=3600, max_memory_bytes=1024 * 1024)
        ids = []
        for idx in range(3):
            t = tm.submit(
                voice_id="mika",
                reference_id="default",
                text=f"Sentence {idx}",
                ref_config={"audio_path": "a.wav", "audio_text": "hi", "language": "English"},
            )
            ids.append(t.task_id)
            deadline = time.time() + 5.0
            while time.time() < deadline:
                cur = tm.get(t.task_id)
                if cur is not None and cur.status == "completed":
                    break
                time.sleep(0.02)

        assert tm.stored_audio_bytes() <= 1024 * 1024
        assert tm.get(ids[0]) is None
        assert tm.get(ids[-1]) is not None
        freed = tm.trim_completed(clear_all=True)
        assert freed >= 700 * 1024
        assert tm.stored_audio_bytes() == 0

    def test_wordsegment_lazy_loading_and_missing_lang_error(self, tmp_path, monkeypatch):
        seg = WordSegment.WordSegmenter()
        assert seg._loaded is False
        (tmp_path / "unigrams.txt").write_text("hello\t1000\nworld\t1000\n", encoding="utf-8")
        (tmp_path / "bigrams.txt").write_text("hello world\t500\n", encoding="utf-8")
        # Deliberately omit words.txt to confirm unused words list is no longer required
        seg.load(str(tmp_path))
        assert seg._loaded is True
        assert seg.words == []
        assert seg.segment("helloworld") == ["hello", "world"]

        # Clear actionable error when optional language package is omitted in slim image
        import importlib

        real_import = importlib.import_module

        def fake_import(name, package=None):
            if "JapaneseG2P" in name:
                raise ModuleNotFoundError("No module named 'pyopenjtalk'", name="pyopenjtalk")
            return real_import(name, package=package)

        monkeypatch.setattr(importlib, "import_module", fake_import)
        with pytest.raises(ImportError, match="GENIE_LANGS"):
            GetPhonesAndBert._get_phones_and_bert_pure_lang("こんにちは", language="japanese")

    def test_server_status_memory_telemetry_and_trim_endpoint(self, monkeypatch):
        monkeypatch.delenv("GENIE_API_KEY", raising=False)
        monkeypatch.delenv("GENIE_API_KEYS", raising=False)
        model_manager.remove_all_character()
        model_manager.character_model_paths["mika"] = "/fake/mika"
        model_manager.character_to_language["mika"] = "Japanese"
        model_manager.character_to_model["mika"] = {"dummy": MagicMock()}
        model_manager.cn_hubert = MagicMock()

        client = TestClient(Server.app)
        status_resp = client.get("/v1/status")
        assert status_resp.status_code == 200
        body = status_resp.json()
        assert "memory" in body
        assert body["memory"]["resident_voices"] == ["mika"]
        assert body["memory"]["resident_voices_count"] == 1
        assert "rss_mb" in body["memory"]

        trim_resp = client.post(
            "/v1/system/trim",
            json={"evict_characters": True, "evict_shared": True, "clear_completed_tasks": True},
        )
        assert trim_resp.status_code == 200
        tbody = trim_resp.json()
        assert tbody["status"] == "ok"
        assert tbody["evicted_characters"] == ["mika"]
        assert "cn_hubert" in tbody["evicted_shared"]
        assert tbody["resident_voices"] == []
        # Registration stays intact for transparent reload
        assert model_manager.has_character("mika") is True
        model_manager.remove_all_character()
