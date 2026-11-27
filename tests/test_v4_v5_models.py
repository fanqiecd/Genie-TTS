"""Comprehensive zero-PyTorch tests for GPT-SoVITS V4, V5dev, and V5turbo support.

Covers:
1. Pure-NumPy V4/V5 Slaney Mel spectrogram, spec norm/denorm, and DiT RoPE / text freqs_cis.
2. Checkpoint architecture detection (`v4`, `v5dev`, `v5turbo`, full & LoRA, `v3` rejected) and
   pure-NumPy PEFT LoRA weight merging.
3. End-to-end zero-PyTorch ONNX conversion + ORT session validation for V4 (LoRA), V5turbo, V5dev (LoRA),
   and 48 kHz HiFi-GAN vocoder (with weight_norm folding).
4. DiT INT8 CPU optimization numerical parity & exact 64-dim partial RoPE verification.
5. End-to-end ORT inference (V4 multi-chunk + CFG, V5turbo 4-step, V5dev CFG + rolling-tail multi-chunk),
   TTSPlayer 48 kHz WAV saving, and FastAPI `/v1/convert`, `/v1/status`, `/v1/voices`, `/v1/audio/speech`,
   and `/v1/tts` 48 kHz integration.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import io
import json
from pathlib import Path
import sys
import wave
import weakref

from fastapi.testclient import TestClient
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA_DIR = SRC / "genie_tts" / "Data"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tests.test_converter_extended import (  # noqa: E402
    _PicklableTorchZipBuilder,
    _make_synthetic_gpt_dict,
    _template_dims,
)

from genie_tts.Audio import MelProcessing  # noqa: E402
from genie_tts.Audio.ReferenceAudio import ReferenceAudio  # noqa: E402
from genie_tts.Converter import Converter, load_state_dict  # noqa: E402
from genie_tts.Converter.v4 import GraphBuilder as v4_gb  # noqa: E402
from genie_tts.Core import Inference, ModelOptimizer  # noqa: E402
from genie_tts.Core.TTSPlayer import TTSPlayer  # noqa: E402
from genie_tts.ModelManager import load_session_with_fp16_conversion, model_manager  # noqa: E402
from genie_tts import Internal, Server  # noqa: E402
from genie_tts.API.VoiceRegistry import voice_registry  # noqa: E402


# ---------------------------------------------------------------------------
# Deterministic synthetic V4 / V5 / HiFi-GAN checkpoint builders (zero PyTorch)
# ---------------------------------------------------------------------------

def _rng_array(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.04, dtype=np.float16) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(dtype)


def _add_weight_norm_conv1d(
    sd: OrderedDict,
    rng: np.random.Generator,
    prefix: str,
    out_ch: int,
    in_ch: int,
    kernel: int,
    *,
    transposed: bool = False,
    with_bias: bool = True,
    use_weight_norm: bool = True,
    dtype=np.float16,
) -> None:
    shape = (in_ch, out_ch, kernel) if transposed else (out_ch, in_ch, kernel)
    w = _rng_array(rng, shape, scale=0.05, dtype=np.float32)
    if use_weight_norm:
        g_shape = (shape[0], 1, 1)
        norm = np.sqrt(np.sum(w * w, axis=(1, 2), keepdims=True) + 1e-12).astype(np.float32)
        sd[f"{prefix}.weight_g"] = norm.reshape(g_shape).astype(dtype)
        sd[f"{prefix}.weight_v"] = w.astype(dtype)
    else:
        sd[f"{prefix}.weight"] = w.astype(dtype)
    if with_bias:
        sd[f"{prefix}.bias"] = np.zeros((out_ch,), dtype=dtype)


def _make_synthetic_v4v5_sovits_dict(
    arch: str,
    *,
    dim: int = 128,
    depth: int = 2,
    mel_dim: int = 100,
    text_dim: int = 512,
    conv_layers: int = 2,
    wns_layers: int = 2,
    seed: int = 42,
    dtype=np.float16,
) -> dict:
    """Build a complete, structurally exact synthetic V4 / V5dev / V5turbo SoVITS checkpoint."""
    rng = np.random.default_rng(seed)
    enc_dims = _template_dims(DATA_DIR / "v2" / "Models" / "t2s_encoder_fp32.onnx")
    v2_tmpl = onnx.load(str(DATA_DIR / "v2" / "Models" / "vits_fp32.onnx"), load_external_data=False)

    sd: OrderedDict = OrderedDict()

    # 1. Encoder SoVITS keys (`ssl_proj.*`, `quantizer.*`)
    for k, dims in enc_dims.items():
        if k.startswith("vits."):
            sd[k[len("vits.") :]] = _rng_array(rng, dims, scale=0.02, dtype=dtype)

    # 2. Pruned `ref_enc` and `enc_p` external initializers from V2 template
    _, ref_tensors = v4_gb._backward_reachable_subgraph(
        v2_tmpl.graph.node, [v4_gb._REF_ENC_GE_TENSOR], {"ref_audio"}
    )
    _, encp_tensors = v4_gb._backward_reachable_subgraph(
        v2_tmpl.graph.node,
        [v4_gb._ENCP_OUT_TENSOR],
        {"text_seq", "pred_semantic", v4_gb._REF_ENC_GE_TENSOR},
    )
    needed_v2 = ref_tensors | encp_tensors
    for init in v2_tmpl.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL or init.name not in needed_v2:
            continue
        bare = init.name[len("vq_model.") :] if init.name.startswith("vq_model.") else init.name
        if bare not in sd:
            sd[bare] = _rng_array(rng, tuple(int(d) for d in init.dims), scale=0.02, dtype=dtype)

    # 3. `bridge` (192 -> 512, k=1) + `wns1` WaveNet (512, k=5, wns_layers, gin=512)
    sd["bridge.0.weight"] = _rng_array(rng, (512, 192, 1), scale=0.03, dtype=dtype)
    sd["bridge.0.bias"] = np.zeros((512,), dtype=dtype)
    sd["wns1.pre.weight"] = _rng_array(rng, (512, 512, 1), scale=0.03, dtype=dtype)
    sd["wns1.pre.bias"] = np.zeros((512,), dtype=dtype)
    _add_weight_norm_conv1d(sd, rng, "wns1.enc.cond_layer", 2 * 512 * wns_layers, 512, 1, dtype=dtype)
    for i in range(wns_layers):
        _add_weight_norm_conv1d(sd, rng, f"wns1.enc.in_layers.{i}", 1024, 512, 5, dtype=dtype)
        rs_out = 1024 if i < wns_layers - 1 else 512
        _add_weight_norm_conv1d(sd, rng, f"wns1.enc.res_skip_layers.{i}", rs_out, 512, 1, dtype=dtype)
    sd["wns1.proj.weight"] = _rng_array(rng, (512, 512, 1), scale=0.03, dtype=dtype)
    sd["wns1.proj.bias"] = np.zeros((512,), dtype=dtype)

    # 4. CFM DiT estimator weights (`cfm.estimator.*`)
    est = "cfm.estimator"
    sd[f"{est}.input_embed.proj.weight"] = _rng_array(rng, (dim, 2 * mel_dim + text_dim), scale=0.03, dtype=dtype)
    sd[f"{est}.input_embed.proj.bias"] = np.zeros((dim,), dtype=dtype)
    cp_groups = 16
    for idx in (0, 2):
        sd[f"{est}.input_embed.conv_pos_embed.conv1d.{idx}.weight"] = _rng_array(
            rng, (dim, dim // cp_groups, 7), scale=0.03, dtype=dtype
        )
        sd[f"{est}.input_embed.conv_pos_embed.conv1d.{idx}.bias"] = np.zeros((dim,), dtype=dtype)

    for bi in range(conv_layers):
        bp = f"{est}.text_embed.text_blocks.{bi}"
        sd[f"{bp}.dwconv.weight"] = _rng_array(rng, (text_dim, 1, 7), scale=0.03, dtype=dtype)
        sd[f"{bp}.dwconv.bias"] = np.zeros((text_dim,), dtype=dtype)
        sd[f"{bp}.norm.weight"] = np.ones((text_dim,), dtype=dtype)
        sd[f"{bp}.norm.bias"] = np.zeros((text_dim,), dtype=dtype)
        sd[f"{bp}.pwconv1.weight"] = _rng_array(rng, (text_dim * 2, text_dim), scale=0.03, dtype=dtype)
        sd[f"{bp}.pwconv1.bias"] = np.zeros((text_dim * 2,), dtype=dtype)
        sd[f"{bp}.grn.gamma"] = np.zeros((1, 1, text_dim * 2), dtype=dtype)
        sd[f"{bp}.grn.beta"] = np.zeros((1, 1, text_dim * 2), dtype=dtype)
        sd[f"{bp}.pwconv2.weight"] = _rng_array(rng, (text_dim, text_dim * 2), scale=0.03, dtype=dtype)
        sd[f"{bp}.pwconv2.bias"] = np.zeros((text_dim,), dtype=dtype)

    # Time (+ optional V4 step dt) embedding
    sd[f"{est}.time_embed.time_mlp.0.weight"] = _rng_array(rng, (dim, 256), scale=0.03, dtype=dtype)
    sd[f"{est}.time_embed.time_mlp.0.bias"] = np.zeros((dim,), dtype=dtype)
    sd[f"{est}.time_embed.time_mlp.2.weight"] = _rng_array(rng, (dim, dim), scale=0.03, dtype=dtype)
    sd[f"{est}.time_embed.time_mlp.2.bias"] = np.zeros((dim,), dtype=dtype)
    if arch == "v4":
        sd[f"{est}.d_embed.time_mlp.0.weight"] = _rng_array(rng, (dim, 256), scale=0.03, dtype=dtype)
        sd[f"{est}.d_embed.time_mlp.0.bias"] = np.zeros((dim,), dtype=dtype)
        sd[f"{est}.d_embed.time_mlp.2.weight"] = _rng_array(rng, (dim, dim), scale=0.03, dtype=dtype)
        sd[f"{est}.d_embed.time_mlp.2.bias"] = np.zeros((dim,), dtype=dtype)

    # Transformer DiT blocks
    for i in range(depth):
        bp = f"{est}.transformer_blocks.{i}"
        sd[f"{bp}.attn_norm.linear.weight"] = _rng_array(rng, (6 * dim, dim), scale=0.02, dtype=dtype)
        sd[f"{bp}.attn_norm.linear.bias"] = np.zeros((6 * dim,), dtype=dtype)
        for proj in ("to_q", "to_k", "to_v", "to_out.0"):
            sd[f"{bp}.attn.{proj}.weight"] = _rng_array(rng, (dim, dim), scale=0.04, dtype=dtype)
            sd[f"{bp}.attn.{proj}.bias"] = np.zeros((dim,), dtype=dtype)
        sd[f"{bp}.ff.ff.0.0.weight"] = _rng_array(rng, (2 * dim, dim), scale=0.04, dtype=dtype)
        sd[f"{bp}.ff.ff.0.0.bias"] = np.zeros((2 * dim,), dtype=dtype)
        sd[f"{bp}.ff.ff.2.weight"] = _rng_array(rng, (dim, 2 * dim), scale=0.04, dtype=dtype)
        sd[f"{bp}.ff.ff.2.bias"] = np.zeros((dim,), dtype=dtype)

    sd[f"{est}.norm_out.linear.weight"] = _rng_array(rng, (2 * dim, dim), scale=0.02, dtype=dtype)
    sd[f"{est}.norm_out.linear.bias"] = np.zeros((2 * dim,), dtype=dtype)
    sd[f"{est}.proj_out.weight"] = _rng_array(rng, (mel_dim, dim), scale=0.04, dtype=dtype)
    sd[f"{est}.proj_out.bias"] = np.zeros((mel_dim,), dtype=dtype)

    return {"weight": sd, "config": {"model": {"version": arch}}}


def _make_synthetic_lora_checkpoint(
    base_payload: dict,
    *,
    rank: int = 8,
    seed: int = 7,
    dtype=np.float16,
) -> dict:
    """Create a realistic PEFT LoRA checkpoint targeting DiT attention projections."""
    rng = np.random.default_rng(seed)
    base_sd = base_payload["weight"]
    lora_sd: OrderedDict = OrderedDict()
    for k, arr in base_sd.items():
        if any(k.endswith(suf) for suf in (".to_q.weight", ".to_k.weight", ".to_v.weight", ".to_out.0.weight")):
            out_f, in_f = arr.shape
            peft_prefix = k[: -len(".weight")].replace("cfm.", "cfm.base_model.model.")
            lora_sd[f"{peft_prefix}.lora_A.default.weight"] = _rng_array(rng, (rank, in_f), scale=0.05, dtype=dtype)
            lora_sd[f"{peft_prefix}.lora_B.default.weight"] = _rng_array(rng, (out_f, rank), scale=0.05, dtype=dtype)
    return {"weight": lora_sd, "lora_rank": rank}


def _make_synthetic_vocoder_dict(
    *,
    in_ch: int = 100,
    init_ch: int = 64,
    upsample_rates: tuple[int, ...] = (10, 6, 2, 2, 2),
    upsample_kernels: tuple[int, ...] = (20, 12, 4, 4, 4),
    resblock_kernels: tuple[int, ...] = (3, 7, 11),
    use_weight_norm: bool = True,
    seed: int = 13,
    dtype=np.float16,
) -> OrderedDict:
    """Build a compact 5-stage 480x (48 kHz) HiFi-GAN Generator state dict."""
    rng = np.random.default_rng(seed)
    sd: OrderedDict = OrderedDict()
    _add_weight_norm_conv1d(sd, rng, "conv_pre", init_ch, in_ch, 7, use_weight_norm=use_weight_norm, dtype=dtype)

    ch = init_ch
    for i, (_u, k) in enumerate(zip(upsample_rates, upsample_kernels)):
        next_ch = ch // 2
        _add_weight_norm_conv1d(
            sd, rng, f"ups.{i}", next_ch, ch, k, transposed=True, use_weight_norm=use_weight_norm, dtype=dtype
        )
        for j, rk in enumerate(resblock_kernels):
            rb_idx = i * len(resblock_kernels) + j
            for m in range(3):
                _add_weight_norm_conv1d(
                    sd, rng, f"resblocks.{rb_idx}.convs1.{m}", next_ch, next_ch, rk, use_weight_norm=use_weight_norm, dtype=dtype
                )
                _add_weight_norm_conv1d(
                    sd, rng, f"resblocks.{rb_idx}.convs2.{m}", next_ch, next_ch, rk, use_weight_norm=use_weight_norm, dtype=dtype
                )
        ch = next_ch

    _add_weight_norm_conv1d(sd, rng, "conv_post", 1, ch, 7, use_weight_norm=use_weight_norm, dtype=dtype)
    return sd


def _write_test_wav(path: Path, sr: int = 32000, seconds: float = 0.5) -> Path:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")
    return path


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Mel Processing & RoPE Tests
# ---------------------------------------------------------------------------

class TestMelProcessingAndRoPE:
    def test_slaney_mel_filterbank_and_v4_mel_frame_rate(self):
        fb = MelProcessing.build_mel_filterbank(sampling_rate=32000, n_fft=1280, num_mels=100, fmin=0.0, fmax=None)
        assert fb.shape == (100, 641)
        assert fb.dtype == np.float32
        assert np.all(fb >= 0.0)
        assert np.all(np.isfinite(fb))
        # Every Mel triangle should have positive area
        assert np.all(fb.sum(axis=1) > 0.0)

        # 1.0 second of 32kHz audio with hop=320 -> exact 100 frames (100 Hz)
        t = np.arange(32000, dtype=np.float32) / 32000.0
        wav = (0.4 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
        mel = MelProcessing.mel_spectrogram_v4(wav)
        assert mel.shape == (1, 100, 100)
        assert mel.dtype == np.float32
        assert np.all(np.isfinite(mel))
        # Tone energy should produce clear contrast across Mel bins
        assert float(mel.max() - mel.min()) > 3.0

    def test_norm_denorm_spec_roundtrip(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-11.0, 1.5, size=(1, 100, 37)).astype(np.float32)
        normed = MelProcessing.norm_spec(x)
        restored = MelProcessing.denorm_spec(normed)
        np.testing.assert_allclose(restored, x, atol=1e-5)

    def test_precompute_dit_rope_and_text_freqs(self):
        cos, sin = MelProcessing.precompute_dit_rope(seq_len=33, dim_head=64)
        assert cos.shape == (1, 33, 64)
        assert sin.shape == (1, 33, 64)
        # Interleaved pairs [c0, c0, c1, c1, ...]
        np.testing.assert_array_equal(cos[:, :, 0::2], cos[:, :, 1::2])
        np.testing.assert_array_equal(sin[:, :, 0::2], sin[:, :, 1::2])
        np.testing.assert_allclose(cos * cos + sin * sin, 1.0, atol=1e-6)

        freqs_cis = MelProcessing.precompute_text_freqs_cis(dim=512, max_pos=128)
        assert freqs_cis.shape == (128, 512)
        assert freqs_cis.dtype == np.float32
        assert np.all(np.isfinite(freqs_cis))


# ---------------------------------------------------------------------------
# 2. V4/V5 Checkpoint Detection & Pure-NumPy LoRA Merging
# ---------------------------------------------------------------------------

class TestV4V5DetectionAndLoRAMerge:
    @pytest.mark.parametrize(
        "magic,expected_arch,expected_supported,expected_lora",
        [
            (b"04", "v4", True, True),
            (b"07", "v5dev", True, True),
            (b"08", "v5turbo", True, True),
            (b"03", "v3", False, True),
        ],
    )
    def test_magic_header_detection_for_v3_v4_v5_lora(
        self, tmp_path, magic, expected_arch, expected_supported, expected_lora
    ):
        pth = tmp_path / f"ckpt_{expected_arch}.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            pth,
            {
                "weight": {
                    "cfm.base_model.model.estimator.transformer_blocks.0.attn.to_q.lora_A.default.weight": np.zeros(
                        (16, 128), dtype=np.float16
                    ),
                    "cfm.base_model.model.estimator.transformer_blocks.0.attn.to_q.lora_B.default.weight": np.zeros(
                        (128, 16), dtype=np.float16
                    ),
                },
                "lora_rank": 16,
            },
            header_magic=magic,
        )
        info = Converter.inspect_checkpoint(str(pth))
        assert info["model_type"] == expected_arch
        assert info["supported"] is expected_supported
        assert info["is_lora"] is expected_lora
        assert info["lora_rank"] == 16
        if expected_supported:
            assert info["sample_rate"] == 48000

    def test_full_v4_and_v5turbo_detection_without_magic_header(self, tmp_path):
        v5_pth = tmp_path / "s2Gv5turbo_custom.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            v5_pth,
            {"weight": {"cfm.estimator.proj_out.weight": np.zeros((100, 128), dtype=np.float16)}},
            header_magic=b"PK",
        )
        info_v5 = Converter.inspect_checkpoint(str(v5_pth))
        assert info_v5["model_type"] == "v5turbo"
        assert info_v5["supported"] is True
        assert info_v5["is_lora"] is False
        assert info_v5["use_step_embedding"] is False

        v4_pth = tmp_path / "s2Gv4_custom.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            v4_pth,
            {
                "weight": {
                    "cfm.estimator.proj_out.weight": np.zeros((100, 128), dtype=np.float16),
                    "cfm.estimator.d_embed.time_mlp.0.weight": np.zeros((128, 256), dtype=np.float16),
                }
            },
            header_magic=b"PK",
        )
        info_v4 = Converter.inspect_checkpoint(str(v4_pth))
        assert info_v4["model_type"] == "v4"
        assert info_v4["supported"] is True
        assert info_v4["use_step_embedding"] is True

    def test_merge_lora_exact_matrix_math(self):
        rng = np.random.default_rng(123)
        base_w = rng.standard_normal((16, 12)).astype(np.float32)
        a = rng.standard_normal((4, 12)).astype(np.float32)
        b = rng.standard_normal((16, 4)).astype(np.float32)
        untouched = rng.standard_normal((8, 8)).astype(np.float16)

        base_sd = {
            "cfm.estimator.transformer_blocks.0.attn.to_q.weight": base_w.astype(np.float16),
            "bridge.0.weight": untouched,
        }
        lora_sd = {
            "cfm.base_model.model.estimator.transformer_blocks.0.attn.to_q.lora_A.default.weight": a.astype(np.float16),
            "cfm.base_model.model.estimator.transformer_blocks.0.attn.to_q.lora_B.default.weight": b.astype(np.float16),
        }

        merged = load_state_dict.merge_lora_state_dict(base_sd, lora_sd, lora_rank=4)
        # Upstream GPT-SoVITS sets lora_alpha == lora_rank -> scaling = 1.0
        expected = base_w.astype(np.float16).astype(np.float32) + (
            b.astype(np.float16).astype(np.float32) @ a.astype(np.float16).astype(np.float32)
        )
        np.testing.assert_allclose(merged["cfm.estimator.transformer_blocks.0.attn.to_q.weight"], expected, atol=2e-2)
        assert merged["bridge.0.weight"] is untouched


# ---------------------------------------------------------------------------
# 3. Conversion, Vocoder, Partial RoPE & DiT INT8 Parity Tests
# ---------------------------------------------------------------------------

class TestV4V5ConversionAndQuantization:
    @pytest.mark.parametrize(
        "arch,use_lora,magic,exp_steps,exp_cfg,exp_step_emb",
        [
            ("v4", True, b"04", 8, 0.0, True),
            ("v5turbo", False, b"PK", 4, 0.0, False),
            ("v5dev", True, b"07", 32, 1.30, False),
        ],
    )
    def test_convert_v4_v5turbo_v5dev_and_vocoder_ort_verified(
        self, tmp_path, arch, use_lora, magic, exp_steps, exp_cfg, exp_step_emb
    ):
        ckpt_path = tmp_path / f"{arch}.ckpt"
        _PicklableTorchZipBuilder.write_zip_checkpoint(ckpt_path, _make_synthetic_gpt_dict())

        base_payload = _make_synthetic_v4v5_sovits_dict(arch, dim=128, depth=2, conv_layers=2, wns_layers=2)
        base_pth = tmp_path / f"base_{arch}.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(base_pth, base_payload)

        if use_lora:
            lora_payload = _make_synthetic_lora_checkpoint(base_payload, rank=8)
            pth_path = tmp_path / f"lora_{arch}.pth"
            _PicklableTorchZipBuilder.write_zip_checkpoint(pth_path, lora_payload, header_magic=magic)
        else:
            pth_path = base_pth

        voc_pth = tmp_path / "vocoder.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(voc_pth, _make_synthetic_vocoder_dict(use_weight_norm=True))

        out_dir = tmp_path / f"onnx_{arch}"
        result = Converter.convert(
            str(ckpt_path),
            str(pth_path),
            str(out_dir),
            verify=True,
            verify_ort=True,
            base_model_path=str(base_pth) if use_lora else None,
            vocoder_pth_path=str(voc_pth),
        )

        assert result["model_type"] == arch
        assert result["sample_rate"] == 48000
        assert result["verified"] is True
        assert result["ort_verified"] is True

        # Validate model_config.json & Internal.check_onnx_model_dir
        Internal.check_onnx_model_dir(out_dir)
        cfg = json.loads((out_dir / "model_config.json").read_text(encoding="utf-8"))
        assert cfg["model_type"] == arch
        assert cfg["sample_rate"] == 48000
        assert cfg["default_sample_steps"] == exp_steps
        assert cfg["default_cfg_rate"] == pytest.approx(exp_cfg)
        assert cfg["use_step_embedding"] is exp_step_emb
        assert cfg["lora_merged"] is use_lora
        assert cfg["vocoder_bundled"] is True

        # Run the converted 48 kHz HiFi-GAN vocoder directly in ORT and verify exact 480x upsampling
        voc_sess = load_session_with_fp16_conversion(
            str(out_dir / "vocoder_fp32.onnx"),
            str(out_dir / "vocoder_fp16.bin"),
            ["CPUExecutionProvider"],
            role="vocoder",
        )
        mel_in = np.zeros((1, 100, 12), dtype=np.float32)
        wav = voc_sess.run(None, {"mel": mel_in})[0]
        assert wav.shape == (1, 1, 12 * 480)
        assert np.all(np.isfinite(wav))
        assert float(np.max(np.abs(wav))) <= 1.0

    def test_standalone_convert_vocoder_api_supports_generator_wrapper(self, tmp_path):
        voc_pth = tmp_path / "g_vocoder.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            voc_pth,
            {"generator": _make_synthetic_vocoder_dict(use_weight_norm=False)},
        )
        out_dir = tmp_path / "voc_only"
        onnx_path = Internal.convert_vocoder(voc_pth, out_dir)
        assert Path(onnx_path).is_file()
        assert (out_dir / "vocoder_fp16.bin").is_file()

    def test_partial_rope_rotates_only_first_dim_head_channels(self, tmp_path):
        """Verify `_emit_partial_rope` matches upstream `x_transformers` (first 64 channels rotated, rest untouched)."""
        bin_path = tmp_path / "rope.bin"
        onnx_path = tmp_path / "rope.onnx"
        b = v4_gb._ExternalFP16Builder("rope.bin", str(bin_path))
        out_name = v4_gb._emit_partial_rope(b, "x", "rope_cos", "rope_sin", rot_dim=64, full_dim=128, prefix="test")
        b.node("Identity", [out_name], ["y"])
        b.save(
            str(onnx_path),
            graph_name="test_rope",
            inputs=[
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "T", 128]),
                helper.make_tensor_value_info("rope_cos", TensorProto.FLOAT, [1, "T", 64]),
                helper.make_tensor_value_info("rope_sin", TensorProto.FLOAT, [1, "T", 64]),
            ],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, "T", 128])],
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(5)
        x = rng.standard_normal((1, 11, 128)).astype(np.float32)
        cos, sin = MelProcessing.precompute_dit_rope(11, dim_head=64)
        y = sess.run(None, {"x": x, "rope_cos": cos, "rope_sin": sin})[0]

        # Channels [64:128] MUST be bit-exact untouched!
        np.testing.assert_array_equal(y[:, :, 64:], x[:, :, 64:])
        # Channels [:64] MUST equal x_rot * cos + rotate_half(x_rot) * sin
        x_rot = x[:, :, :64]
        x1 = x_rot[:, :, 0::2]
        x2 = x_rot[:, :, 1::2]
        rot_half = np.stack([-x2, x1], axis=-1).reshape(1, 11, 64)
        expected_rot = x_rot * cos + rot_half * sin
        np.testing.assert_allclose(y[:, :, :64], expected_rot, atol=1e-5)

    def test_dit_int8_quantization_parity_and_node_injection(self, tmp_path, monkeypatch):
        payload = _make_synthetic_v4v5_sovits_dict("v5turbo", dim=128, depth=2, conv_layers=1, wns_layers=1)
        out_dir = tmp_path / "dit_q"
        _, dit_onnx, _ = v4_gb.build_cfm_dit_models(payload["weight"], str(out_dir), use_step_embedding=False)
        dit_bin = str(out_dir / "cfm_dit_fp16.bin")

        # Verify optimizer actually quantizes MatMul weights into fused DynamicQuantizeMatMul
        proto = onnx.load(dit_onnx, load_external_data=False)
        fp16_mm = np.memmap(dit_bin, dtype=np.float16, mode="r")
        monkeypatch.setenv("GENIE_CFM_PRECISION", "int8")
        ext_inits: dict[str, np.ndarray] = {}
        _, quantized_ops = ModelOptimizer.optimize_cfm_dit_proto(proto, fp16_mm, external_initializers=ext_inits)
        del fp16_mm
        assert quantized_ops > 0
        op_types = {n.op_type for n in proto.graph.node}
        assert "DynamicQuantizeMatMul" in op_types

        # Compare FP32 vs INT8 ORT outputs numerically
        monkeypatch.setenv("GENIE_CFM_PRECISION", "fp32")
        sess_fp32 = load_session_with_fp16_conversion(dit_onnx, dit_bin, ["CPUExecutionProvider"], role="cfm_dit")
        monkeypatch.setenv("GENIE_CFM_PRECISION", "int8")
        sess_int8 = load_session_with_fp16_conversion(dit_onnx, dit_bin, ["CPUExecutionProvider"], role="cfm_dit")

        rng = np.random.default_rng(99)
        cos, sin = MelProcessing.precompute_dit_rope(16, dim_head=64)
        feed = {
            "x": rng.standard_normal((1, 100, 16)).astype(np.float32),
            "static_cond": rng.standard_normal((1, 16, 128)).astype(np.float32),
            "t": np.array([0.25], dtype=np.float32),
            "rope_cos": cos,
            "rope_sin": sin,
        }
        out_fp32 = sess_fp32.run(None, feed)[0].reshape(-1)
        out_int8 = sess_int8.run(None, feed)[0].reshape(-1)
        assert np.all(np.isfinite(out_int8))
        cos_sim = float(np.dot(out_fp32, out_int8) / (np.linalg.norm(out_fp32) * np.linalg.norm(out_int8) + 1e-12))
        assert cos_sim > 0.995


# ---------------------------------------------------------------------------
# 4. End-to-End ORT Inference (V4, V5turbo, V5dev), TTSPlayer & FastAPI Tests
# ---------------------------------------------------------------------------

def _build_converted_model(tmp_path: Path, arch: str) -> Path:
    ckpt_path = tmp_path / f"{arch}.ckpt"
    pth_path = tmp_path / f"{arch}.pth"
    voc_path = tmp_path / f"{arch}_voc.pth"
    _PicklableTorchZipBuilder.write_zip_checkpoint(ckpt_path, _make_synthetic_gpt_dict())
    _PicklableTorchZipBuilder.write_zip_checkpoint(
        pth_path, _make_synthetic_v4v5_sovits_dict(arch, dim=128, depth=2, conv_layers=2, wns_layers=2)
    )
    _PicklableTorchZipBuilder.write_zip_checkpoint(voc_path, _make_synthetic_vocoder_dict(use_weight_norm=False))
    out_dir = tmp_path / f"model_{arch}"
    Converter.convert(str(ckpt_path), str(pth_path), str(out_dir), vocoder_pth_path=str(voc_path), verify=True)
    return out_dir


def _make_stub_reference_audio(wav_path: Path) -> ReferenceAudio:
    """Construct a ReferenceAudio instance without loading external CN-HuBERT / G2P models."""
    ref = object.__new__(ReferenceAudio)
    ref.prompt_wav = str(wav_path)
    ref.prompt_text = "测试参考音频。"
    ref.language = "Chinese"
    ref.phonemes_seq = np.array([[10, 20, 30, 40, 50]], dtype=np.int64)
    ref.text_bert = np.zeros((5, 1024), dtype=np.float32)
    ref.ssl_content = np.zeros((1, 768, 12), dtype=np.float32)
    t = np.arange(16000, dtype=np.float32) / 32000.0
    ref.audio_32k = (0.2 * np.sin(2.0 * np.pi * 440.0 * t))[None, :].astype(np.float32)  # 0.5s -> 50 mel frames
    ref.global_emb = None
    ref.global_emb_advanced = None
    ref._mel_v4_norm = None
    ref._v4_ge_cache = weakref.WeakKeyDictionary()
    return ref


class TestV4V5EndToEndInferenceAndFastAPI:
    @pytest.fixture(autouse=True)
    def _clean_state(self):
        Inference.tts_client.stop_event.clear()
        yield
        Inference.tts_client.stop_event.clear()
        for vk in list(model_manager.character_model_paths.keys()):
            model_manager.remove_character(vk)
        Internal._reference_audios.clear()
        voice_registry.clear()
        ReferenceAudio.clear_cache()

    def test_e2e_v4_v5turbo_v5dev_cfm_chunking_cfg_and_ttsplayer_48khz(self, tmp_path, monkeypatch):
        wav_path = _write_test_wav(tmp_path / "ref.wav", sr=32000, seconds=0.5)
        ref_audio = _make_stub_reference_audio(wav_path)

        monkeypatch.setattr(
            Inference,
            "get_phones_and_bert",
            lambda text, language="Chinese": (
                np.array([[11, 22, 33, 44]], dtype=np.int64),
                np.zeros((4, 1024), dtype=np.float32),
            ),
        )
        # Return 10 target semantic tokens (-> 40 mel frames -> 40*480 = 19200 samples @ 48 kHz)
        # and 10 prompt semantic tokens (-> 40 ref mel frames)
        monkeypatch.setattr(
            Inference.tts_client,
            "t2s_cpu",
            lambda *args, return_prompts=False, **kwargs: (
                (np.arange(1, 11, dtype=np.int64).reshape(1, 1, 10), np.arange(1, 11, dtype=np.int64).reshape(1, 10))
                if return_prompts
                else np.arange(1, 11, dtype=np.int64).reshape(1, 1, 10)
            ),
        )

        # 1) V5turbo (4 steps, cfg=0.0, single chunk)
        v5t_dir = _build_converted_model(tmp_path, "v5turbo")
        assert model_manager.load_character("char_v5t", str(v5t_dir), "Chinese") is True
        gsv_v5t = model_manager.get("char_v5t")
        assert gsv_v5t is not None
        assert gsv_v5t.MODEL_TYPE == "v5turbo"
        assert gsv_v5t.SAMPLE_RATE == 48000

        audio_v5t = Inference.tts_client.tts(
            text="你好世界",
            prompt_audio=ref_audio,
            encoder=gsv_v5t.T2S_ENCODER,
            first_stage_decoder=gsv_v5t.T2S_FIRST_STAGE_DECODER,
            stage_decoder=gsv_v5t.T2S_STAGE_DECODER,
            vocoder=gsv_v5t.VITS,
            prompt_encoder=None,
            language="Chinese",
            gsv_model=gsv_v5t,
            seed=42,
        )
        assert audio_v5t is not None
        assert audio_v5t.shape == (40 * 480,)
        assert np.all(np.isfinite(audio_v5t))

        # 2) V5dev (CFG=1.30 + forced multi-chunk rolling tail with small chunk budget!)
        v5d_dir = _build_converted_model(tmp_path, "v5dev")
        assert model_manager.load_character("char_v5d", str(v5d_dir), "Chinese") is True
        gsv_v5d = model_manager.get("char_v5d")
        assert gsv_v5d is not None
        monkeypatch.setattr(Inference, "V5_MAX_TARGET_CHUNK_FRAMES", 15)  # 40 frames -> 3 rolling chunks!
        monkeypatch.setattr(Inference, "V5_ROLLING_TAIL_FRAMES", 8)
        audio_v5d = Inference.tts_client.tts(
            text="你好世界",
            prompt_audio=ref_audio,
            encoder=gsv_v5d.T2S_ENCODER,
            first_stage_decoder=gsv_v5d.T2S_FIRST_STAGE_DECODER,
            stage_decoder=gsv_v5d.T2S_STAGE_DECODER,
            vocoder=gsv_v5d.VITS,
            prompt_encoder=None,
            language="Chinese",
            gsv_model=gsv_v5d,
            sample_steps=2,
            cfg_rate=1.30,
            seed=7,
        )
        assert audio_v5d is not None
        assert audio_v5d.shape == (40 * 480,)
        assert np.all(np.isfinite(audio_v5d))

        # 3) V4 (dt step embedding + forced multi-chunk + explicit CFG drop_text=True)
        v4_dir = _build_converted_model(tmp_path, "v4")
        assert model_manager.load_character("char_v4", str(v4_dir), "Chinese") is True
        gsv_v4 = model_manager.get("char_v4")
        assert gsv_v4 is not None
        monkeypatch.setattr(Inference, "V4_T_REF", 20)
        monkeypatch.setattr(Inference, "V4_T_CHUNK", 36)  # chunk_len = 16 -> 3 chunks for 40 frames!
        audio_v4 = Inference.tts_client.tts(
            text="你好世界",
            prompt_audio=ref_audio,
            encoder=gsv_v4.T2S_ENCODER,
            first_stage_decoder=gsv_v4.T2S_FIRST_STAGE_DECODER,
            stage_decoder=gsv_v4.T2S_STAGE_DECODER,
            vocoder=gsv_v4.VITS,
            prompt_encoder=None,
            language="Chinese",
            gsv_model=gsv_v4,
            sample_steps=2,
            cfg_rate=0.5,
            seed=11,
        )
        assert audio_v4 is not None
        assert audio_v4.shape == (40 * 480,)
        assert np.all(np.isfinite(audio_v4))

        # 4) Verify TTSPlayer saves 48 kHz WAV header for V5turbo character
        player = TTSPlayer()
        out_wav = tmp_path / "player_48k.wav"
        try:
            player.start_session(play=False, split=False, save_path=str(out_wav), speaker="char_v5t", prompt_audio=ref_audio)
            player.feed("你好世界")
            player.end_session()
            player.wait_for_tts_completion()
        finally:
            player.stop()

        assert out_wav.is_file()
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getframerate() == 48000
            assert wf.getnframes() == 40 * 480

    def test_fastapi_v5turbo_convert_status_and_48khz_tts_endpoints(self, tmp_path, monkeypatch):
        wav_path = _write_test_wav(tmp_path / "ref_api.wav", sr=32000, seconds=0.5)
        ckpt_path = tmp_path / "api_v5t.ckpt"
        pth_path = tmp_path / "api_v5t.pth"
        voc_path = tmp_path / "api_voc.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(ckpt_path, _make_synthetic_gpt_dict())
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            pth_path, _make_synthetic_v4v5_sovits_dict("v5turbo", dim=128, depth=2, conv_layers=2, wns_layers=2)
        )
        _PicklableTorchZipBuilder.write_zip_checkpoint(voc_path, _make_synthetic_vocoder_dict(use_weight_norm=False))

        # Patch ReferenceAudio construction & G2P/T2S so the live FastAPI call runs full V5 CFM + Vocoder ONNX offline
        stub_ref = _make_stub_reference_audio(wav_path)
        monkeypatch.setattr(Server.synthesis_engine.__class__, "__module__", Server.synthesis_engine.__class__.__module__)
        monkeypatch.setattr("genie_tts.API.SynthesisEngine.ReferenceAudio", lambda **kwargs: stub_ref)
        monkeypatch.setattr(
            Inference,
            "get_phones_and_bert",
            lambda text, language="Chinese": (
                np.array([[11, 22, 33]], dtype=np.int64),
                np.zeros((3, 1024), dtype=np.float32),
            ),
        )
        monkeypatch.setattr(
            Inference.tts_client,
            "t2s_cpu",
            lambda *args, return_prompts=False, **kwargs: (
                (np.arange(1, 7, dtype=np.int64).reshape(1, 1, 6), np.arange(1, 9, dtype=np.int64).reshape(1, 8))
                if return_prompts
                else np.arange(1, 7, dtype=np.int64).reshape(1, 1, 6)
            ),
        )

        client = TestClient(Server.app)
        out_dir = tmp_path / "api_converted_v5t"

        # 1. Convert + immediately load into live server via /v1/convert
        conv_resp = client.post(
            "/v1/convert",
            json={
                "ckpt_path": str(ckpt_path),
                "pth_path": str(pth_path),
                "vocoder_pth_path": str(voc_path),
                "output_dir": str(out_dir),
                "load_as_voice": "api_v5t",
                "language": "zh",
                "verify": True,
            },
        )
        assert conv_resp.status_code == 200, conv_resp.text
        conv_data = conv_resp.json()
        assert conv_data["model_type"] == "v5turbo"
        assert conv_data["loaded_voice"]["model_type"] == "v5turbo"
        assert conv_data["loaded_voice"]["sample_rate"] == 48000

        # Register reference audio without touching external HuBERT
        voice_registry.register_reference(
            voice_id="api_v5t",
            audio_path=str(wav_path),
            audio_text="参考音频",
            language="zh",
            validate_audio=False,
        )

        # 2. Check /v1/status reports cfm_precision & vocoders_loaded
        status_resp = client.get("/v1/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["cpu_optimization"]["cfm_precision"] in {"int8", "fp32"}
        assert "vocoders_loaded" in status_json["shared_models"]

        # 3. OpenAI /v1/audio/speech defaults to native 48 kHz WAV for V5turbo!
        speech_resp = client.post(
            "/v1/audio/speech",
            json={
                "model": "genie-tts",
                "voice": "api_v5t",
                "input": "你好世界",
                "response_format": "wav",
                "sample_steps": 2,
                "cfg_rate": 0.0,
            },
        )
        assert speech_resp.status_code == 200, speech_resp.text
        assert speech_resp.headers["X-Audio-Sample-Rate"] == "48000"
        with wave.open(io.BytesIO(speech_resp.content), "rb") as wf:
            assert wf.getframerate() == 48000
            assert wf.getnframes() == 24 * 480  # 6 semantic tokens -> 24 mel frames -> 11520 samples @ 48 kHz

        # 4. Vendor /v1/tts JSON mode + explicit downsampling to 24 kHz
        tts_resp = client.post(
            "/v1/tts",
            json={
                "voice": "api_v5t",
                "text": "你好世界",
                "response_format": "wav",
                "return_type": "json",
                "sample_rate": 24000,
                "sample_steps": 2,
            },
        )
        assert tts_resp.status_code == 200, tts_resp.text
        tts_json = tts_resp.json()
        assert tts_json["sample_rate"] == 24000
        raw_wav = base64.b64decode(tts_json["audio_base64"])
        with wave.open(io.BytesIO(raw_wav), "rb") as wf:
            assert wf.getframerate() == 24000
            assert wf.getnframes() == 24 * 240
