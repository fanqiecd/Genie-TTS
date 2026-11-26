import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest

# Ensure dummy GenieData is initialized before genie_tts imports
import test_issue_fixes  # noqa: F401

from genie_tts.Core.Inference import GENIE  # noqa: E402
from genie_tts.Core.ModelOptimizer import (  # noqa: E402
    T2S_PRECISION_FP32,
    T2S_PRECISION_INT8,
    T2S_PRECISION_RAW,
    create_cpu_session_options,
    detect_physical_cores,
    fold_vits_weight_norm_proto,
    get_t2s_precision,
    inject_fp16_external_data_memmap,
    open_fp16_memmap,
    optimize_t2s_decoder_proto,
    resolve_intra_threads,
)
from genie_tts.ModelManager import load_session_with_fp16_conversion  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FIRST_ONNX = REPO_ROOT / "src" / "genie_tts" / "Data" / "v2" / "Models" / "t2s_first_stage_decoder_fp32.onnx"
STAGE_ONNX = REPO_ROOT / "src" / "genie_tts" / "Data" / "v2" / "Models" / "t2s_stage_decoder_fp32.onnx"
VITS_V2_ONNX = REPO_ROOT / "src" / "genie_tts" / "Data" / "v2" / "Models" / "vits_fp32.onnx"
VITS_V2PP_ONNX = REPO_ROOT / "src" / "genie_tts" / "Data" / "v2ProPlus" / "Models" / "vits_fp32.onnx"


def _make_synthetic_fp16_array(onnx_path: Path, seed: int = 42, scale: float = 0.02) -> np.ndarray:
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
    return (rng.standard_normal(max_end // 4).astype(np.float32) * scale + 0.005).astype(np.float16)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class TestCpuSessionTuning:
    def test_physical_core_detection_and_role_thread_heuristics(self, monkeypatch):
        monkeypatch.delenv("GENIE_ORT_INTRA_THREADS", raising=False)
        monkeypatch.delenv("GENIE_ORT_T2S_STAGE_THREADS", raising=False)

        cores = detect_physical_cores()
        assert 1 <= cores <= (os.cpu_count() or 1)

        stage_threads = resolve_intra_threads("t2s_stage")
        vits_threads = resolve_intra_threads("vits")
        assert 1 <= stage_threads <= 4
        assert 1 <= vits_threads <= 8
        assert stage_threads <= vits_threads

        # Explicit overrides take priority
        monkeypatch.setenv("GENIE_ORT_INTRA_THREADS", "6")
        assert resolve_intra_threads("vits") == 6
        assert resolve_intra_threads("t2s_stage") == 6

        monkeypatch.setenv("GENIE_ORT_T2S_STAGE_THREADS", "2")
        assert resolve_intra_threads("t2s_stage") == 2
        assert resolve_intra_threads("vits") == 6

    def test_create_cpu_session_options_and_precision_env(self, monkeypatch):
        monkeypatch.setenv("GENIE_ORT_ALLOW_SPINNING", "0")
        so = create_cpu_session_options(role="t2s_stage")
        assert so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
        assert so.inter_op_num_threads == 1
        assert so.enable_cpu_mem_arena is True

        monkeypatch.delenv("GENIE_T2S_PRECISION", raising=False)
        assert get_t2s_precision() == T2S_PRECISION_INT8
        monkeypatch.setenv("GENIE_T2S_PRECISION", "fp32")
        assert get_t2s_precision() == T2S_PRECISION_FP32
        monkeypatch.setenv("GENIE_T2S_PRECISION", "raw")
        assert get_t2s_precision() == T2S_PRECISION_RAW


class TestT2SGraphOptimizationAndZeroCopyOrtValue:
    @pytest.fixture(scope="class")
    @classmethod
    def t2s_fp16(cls):
        return _make_synthetic_fp16_array(STAGE_ONNX, seed=123, scale=0.02)

    def test_first_and_stage_decoder_fusion_accuracy_size_and_shared_cache(self, t2s_fp16):
        rng = np.random.default_rng(99)
        shared_cache = {}

        # 1. Raw baseline vs Fused FP32 vs Fused INT8 for first_stage_decoder
        m_first_raw = inject_fp16_external_data_memmap(onnx.load(str(FIRST_ONNX), load_external_data=False), t2s_fp16)
        m_first_fp32, fl_f32 = optimize_t2s_decoder_proto(
            onnx.load(str(FIRST_ONNX), load_external_data=False),
            fp16_arr=t2s_fp16,
            is_stage=False,
            precision=T2S_PRECISION_FP32,
        )
        m_first_int8, fl_i8 = optimize_t2s_decoder_proto(
            onnx.load(str(FIRST_ONNX), load_external_data=False),
            fp16_arr=t2s_fp16,
            is_stage=False,
            precision=T2S_PRECISION_INT8,
            shared_weight_cache=shared_cache,
        )

        assert fl_f32 == 24
        assert fl_i8 == 24
        assert len(m_first_int8.graph.node) < len(m_first_raw.graph.node) // 4
        # 24 layers * 4 projections + 1 ar_predict_layer = 97 cached weights
        assert len(shared_cache) == 97

        # Reusing shared_cache on stage_decoder should hit all 97 weights without adding new ones
        m_stage_raw = inject_fp16_external_data_memmap(onnx.load(str(STAGE_ONNX), load_external_data=False), t2s_fp16)
        m_stage_fp32, sl_f32 = optimize_t2s_decoder_proto(
            onnx.load(str(STAGE_ONNX), load_external_data=False),
            fp16_arr=t2s_fp16,
            is_stage=True,
            precision=T2S_PRECISION_FP32,
        )
        m_stage_int8, sl_i8 = optimize_t2s_decoder_proto(
            onnx.load(str(STAGE_ONNX), load_external_data=False),
            fp16_arr=t2s_fp16,
            is_stage=True,
            precision=T2S_PRECISION_INT8,
            shared_weight_cache=shared_cache,
        )
        assert sl_f32 == 24
        assert sl_i8 == 24
        assert len(shared_cache) == 97
        assert len(m_stage_int8.graph.node) < len(m_stage_raw.graph.node) // 4

        # Verify >3.5x serialized model size reduction in INT8 mode
        raw_bytes = len(m_stage_raw.SerializeToString())
        int8_bytes = len(m_stage_int8.SerializeToString())
        assert raw_bytes / int8_bytes > 3.5

        # Deterministic logit & KV-cache accuracy checks (before RandomNormalLike sampling)
        def eval_with_logits(proto, feed, out_names):
            copy = onnx.ModelProto()
            copy.CopyFrom(proto)
            copy.graph.output.append(helper.make_tensor_value_info("/ar_predict_layer/MatMul_output_0", TensorProto.FLOAT, None))
            sess = ort.InferenceSession(
                copy.SerializeToString(),
                providers=["CPUExecutionProvider"],
                sess_options=create_cpu_session_options("t2s_stage"),
            )
            return sess.run(out_names, feed)

        first_feed = {
            "x": rng.standard_normal((1, 20, 512)).astype(np.float32) * 0.1,
            "prompts": np.ones((1, 30), dtype=np.int64),
        }
        ref_l, ref_k = eval_with_logits(m_first_raw, first_feed, ["/ar_predict_layer/MatMul_output_0", "present_k_layer_23"])
        f32_l, f32_k = eval_with_logits(m_first_fp32, first_feed, ["/ar_predict_layer/MatMul_output_0", "present_k_layer_23"])
        i8_l, i8_k = eval_with_logits(m_first_int8, first_feed, ["/ar_predict_layer/MatMul_output_0", "present_k_layer_23"])

        assert np.max(np.abs(ref_l - f32_l)) < 1e-6
        assert _cosine_sim(ref_l, f32_l) > 0.999999
        assert f32_k.shape == ref_k.shape == (50, 1, 512)
        assert _cosine_sim(ref_k, f32_k) > 0.999999

        assert _cosine_sim(ref_l, i8_l) > 0.9995
        assert int(np.argmax(ref_l)) == int(np.argmax(i8_l))
        assert i8_k.shape == (50, 1, 512)
        assert _cosine_sim(ref_k, i8_k) > 0.9995

        # Same deterministic logit accuracy check on stage_decoder
        stage_feed = {
            "iy": np.ones((1, 31), dtype=np.int64),
            "iy_emb": rng.standard_normal((1, 31, 512)).astype(np.float32) * 0.1,
        }
        for layer in range(24):
            stage_feed[f"past_k_layer_{layer}"] = rng.standard_normal((50, 1, 512)).astype(np.float32) * 0.1
            stage_feed[f"past_v_layer_{layer}"] = rng.standard_normal((50, 1, 512)).astype(np.float32) * 0.1

        s_ref = eval_with_logits(m_stage_raw, stage_feed, ["/ar_predict_layer/MatMul_output_0"])[0]
        s_f32 = eval_with_logits(m_stage_fp32, stage_feed, ["/ar_predict_layer/MatMul_output_0"])[0]
        s_i8 = eval_with_logits(m_stage_int8, stage_feed, ["/ar_predict_layer/MatMul_output_0"])[0]

        assert np.max(np.abs(s_ref - s_f32)) < 1e-6
        assert _cosine_sim(s_ref, s_f32) > 0.999999
        assert _cosine_sim(s_ref, s_i8) > 0.9995
        assert int(np.argmax(s_ref)) == int(np.argmax(s_i8))

    def test_end_to_end_ort_value_zero_copy_t2s_cpu(self, tmp_path, t2s_fp16, monkeypatch):
        # Write synthetic shared fp16 bin and load BOTH real ORT sessions via load_session_with_fp16_conversion
        bin_path = tmp_path / "t2s_shared_fp16.bin"
        t2s_fp16.tofile(str(bin_path))

        shared_mm = open_fp16_memmap(str(bin_path))
        shared_cache = {}
        first_sess = load_session_with_fp16_conversion(
            str(FIRST_ONNX),
            str(bin_path),
            ["CPUExecutionProvider"],
            role="t2s_first",
            fp16_memmap=shared_mm,
            shared_weight_cache=shared_cache,
            t2s_precision=T2S_PRECISION_INT8,
        )
        stage_sess = load_session_with_fp16_conversion(
            str(STAGE_ONNX),
            str(bin_path),
            ["CPUExecutionProvider"],
            role="t2s_stage",
            fp16_memmap=shared_mm,
            shared_weight_cache=shared_cache,
            t2s_precision=T2S_PRECISION_INT8,
        )
        del shared_mm

        # Cap MAX_T2S_STEPS to 5 so test runs fast even with random synthetic weights
        monkeypatch.setattr("genie_tts.Core.Inference.MAX_T2S_STEPS", 5)

        class _FakeEncoder:
            def run(self, _out, _inp):
                rng = np.random.default_rng(7)
                x = rng.standard_normal((1, 10, 512)).astype(np.float32) * 0.1
                prompts = np.array([[901, 902, 903, 904, 905]], dtype=np.int64)
                return x, prompts

        engine = GENIE()
        tokens = engine.t2s_cpu(
            ref_seq=np.ones((1, 5), dtype=np.int64),
            ref_bert=np.zeros((5, 1024), dtype=np.float32),
            text_seq=np.ones((1, 5), dtype=np.int64),
            text_bert=np.zeros((5, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 5), dtype=np.float32),
            encoder=_FakeEncoder(),
            first_stage_decoder=first_sess,
            stage_decoder=stage_sess,
        )

        # With random weights, either generated 1..6 valid tokens (none from prompts) or returned None on all EOS
        if tokens is not None:
            assert tokens.ndim == 3 and tokens.shape[0] == 1 and tokens.shape[1] == 1
            assert 1 <= tokens.shape[2] <= 6
            assert np.all(tokens < 1024)
            # Never leaks the sentinel prompt tokens [901..905] as a prefix
            assert tokens[0, 0, :5].tolist() != [901, 902, 903, 904, 905]


class TestVitsWeightNormFolding:
    @pytest.mark.parametrize("vits_path,is_v2pp", [(VITS_V2_ONNX, False), (VITS_V2PP_ONNX, True)])
    def test_vits_weight_norm_folding_is_lossless(self, vits_path, is_v2pp, monkeypatch):
        monkeypatch.setenv("GENIE_FOLD_VITS_WEIGHT_NORM", "1")
        fp16_arr = _make_synthetic_fp16_array(vits_path, seed=17, scale=0.05)

        m_orig = inject_fp16_external_data_memmap(onnx.load(str(vits_path), load_external_data=False), fp16_arr)
        m_fold, folded = fold_vits_weight_norm_proto(onnx.load(str(vits_path), load_external_data=False), fp16_arr)

        assert folded == 131
        # At least 3 nodes per triple (ReduceL2 + Div + Mul) removed
        assert len(m_fold.graph.node) <= len(m_orig.graph.node) - 131 * 3

        s_orig = ort.InferenceSession(
            m_orig.SerializeToString(),
            providers=["CPUExecutionProvider"],
            sess_options=create_cpu_session_options("vits"),
        )
        s_fold = ort.InferenceSession(
            m_fold.SerializeToString(),
            providers=["CPUExecutionProvider"],
            sess_options=create_cpu_session_options("vits"),
        )

        if is_v2pp:
            feed = {
                "text_seq": np.ones((1, 16), dtype=np.int64),
                "pred_semantic": np.ones((1, 1, 20), dtype=np.int64),
                "ge": np.full((1, 1024, 1), 0.05, dtype=np.float32),
                "ge_advanced": np.full((1, 512, 1), 0.05, dtype=np.float32),
            }
        else:
            feed = {
                "text_seq": np.ones((1, 16), dtype=np.int64),
                "pred_semantic": np.ones((1, 1, 20), dtype=np.int64),
                "ref_audio": np.full((1, 16000), 0.05, dtype=np.float32),
            }

        out_orig = s_orig.run(None, feed)[0]
        out_fold = s_fold.run(None, feed)[0]
        assert out_orig.shape == out_fold.shape
        assert np.max(np.abs(out_orig - out_fold)) < 1e-6
