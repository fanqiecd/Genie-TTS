import hashlib
import io
import json
import os
import pickle
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

# Ensure test_issue_fixes initializes dummy GenieData before importing genie_tts
import test_issue_fixes  # noqa: F401

from genie_tts import Internal, Server  # noqa: E402
from genie_tts.Converter import Converter, HubDiscovery, load_state_dict  # noqa: E402
from genie_tts.Converter.__main__ import main as cli_main  # noqa: E402
from genie_tts.Converter.v2.Converter import find_ckpt_and_pth  # noqa: E402
from genie_tts.ModelManager import load_session_with_fp16_conversion  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "src" / "genie_tts" / "Data"


# ---------------------------------------------------------------------------
# Authentic PyTorch ZIP & Safetensors synthetic checkpoint writers (zero-PyTorch!)
# ---------------------------------------------------------------------------

class _FakeStorageType:
    pass


class _PicklableTorchZipBuilder:
    """Writes authentic PyTorch >= 1.6 ZIP archives (archive/data.pkl + archive/data/<idx>) without torch."""

    DTYPE_TO_STORAGE = {
        "float32": ("torch", "FloatStorage"),
        "float16": ("torch", "HalfStorage"),
        "bfloat16": ("torch", "BFloat16Storage"),
        "int64": ("torch", "LongStorage"),
    }

    @classmethod
    def write_zip_checkpoint(
        cls,
        path: Path,
        root_obj,
        *,
        header_magic: bytes = b"PK",
        compress: bool = False,
    ) -> None:
        storages = []  # (key, raw_bytes)

        class _TensorPlaceholder:
            def __init__(self, arr: np.ndarray, dtype_name: str, stride=None, offset: int = 0):
                self.arr = arr
                self.dtype_name = dtype_name
                self.stride = stride
                self.offset = offset

        # Convert numpy arrays inside nested dicts into placeholders backed by persistent storages
        def _wrap(obj):
            if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "__raw_tensor__":
                _, arr, dtype_name, stride = obj
                return _TensorPlaceholder(arr, dtype_name, stride=stride)
            if isinstance(obj, np.ndarray):
                return _TensorPlaceholder(obj, str(obj.dtype))
            if isinstance(obj, OrderedDict):
                return OrderedDict((k, _wrap(v)) for k, v in obj.items())
            if isinstance(obj, dict):
                return {k: _wrap(v) for k, v in obj.items()}
            return obj

        wrapped = _wrap(root_obj)

        # Dynamically construct a pickle stream referencing torch._utils._rebuild_tensor_v2 + persistent_id
        class _PyTorchPickler(pickle.Pickler):
            def persistent_id(self, obj):
                if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "__storage__":
                    _, dtype_name, raw_bytes, numel = obj
                    key = str(len(storages))
                    storages.append((key, raw_bytes))
                    mod, name = cls.DTYPE_TO_STORAGE[dtype_name]
                    st_cls = type(name, (), {"__module__": mod})
                    # Provide a global-resolvable fake via reducer
                    return ("storage", _GlobalRef(mod, name), key, "cpu", numel)
                return None

        # Use a clean custom pickler that emits GLOBAL opcodes for torch._utils._rebuild_tensor_v2 & storage classes
        pkl_buf = io.BytesIO()
        cls._dump_pytorch_pickle(pkl_buf, wrapped, storages)

        zip_buf = io.BytesIO()
        comp = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        with zipfile.ZipFile(zip_buf, "w", compression=comp) as zf:
            zf.writestr("archive/data.pkl", pkl_buf.getvalue())
            zf.writestr("archive/byteorder", "little")
            for key, raw_bytes in storages:
                zf.writestr(f"archive/data/{key}", raw_bytes)

        data = bytearray(zip_buf.getvalue())
        assert data[:2] == b"PK"
        if header_magic != b"PK":
            assert len(header_magic) == 2
            data[0:2] = header_magic
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(data))

    @classmethod
    def _dump_pytorch_pickle(cls, bio: io.BytesIO, obj, storages: list) -> None:
        # Build a tiny pickle protocol 2 emitter using pickletools-compatible opcodes via pickle.Pickler dispatch
        import types
        import sys

        # Temporarily register tiny stub modules ONLY during serialization of the test fixture
        torch_mod = types.ModuleType("torch")
        torch_utils_mod = types.ModuleType("torch._utils")
        omega_mod = types.ModuleType("omegaconf")

        for name in ("FloatStorage", "HalfStorage", "BFloat16Storage", "LongStorage"):
            st = type(name, (), {"__module__": "torch", "__qualname__": name})
            setattr(torch_mod, name, st)

        def _rebuild_tensor_v2(*args):
            raise NotImplementedError

        _rebuild_tensor_v2.__module__ = "torch._utils"
        _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
        torch_utils_mod._rebuild_tensor_v2 = _rebuild_tensor_v2
        torch_mod._utils = torch_utils_mod

        class DictConfig:
            __module__ = "omegaconf"
            __qualname__ = "DictConfig"

            def __init__(self, d=None):
                self.data = d or {}

        omega_mod.DictConfig = DictConfig

        class _StorageMarker:
            def __init__(self, dtype_name: str, raw_bytes: bytes, numel: int):
                self.dtype_name = dtype_name
                self.raw_bytes = raw_bytes
                self.numel = numel

        def _replace_placeholders(node):
            if hasattr(node, "arr") and hasattr(node, "dtype_name"):
                arr = node.arr
                dtype_name = node.dtype_name
                if dtype_name == "bfloat16":
                    # Pack float32 -> bfloat16 uint16 (upper 16 bits)
                    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
                    u16 = (u32 >> np.uint32(16)).astype("<u2")
                    raw_bytes = u16.tobytes()
                    numel = u16.size
                    shape = tuple(int(d) for d in arr.shape)
                elif node.stride is not None:
                    # Preserve underlying base buffer order and custom shape/stride to test non-contiguous views
                    base_arr, target_shape = arr
                    np_arr = np.ascontiguousarray(base_arr)
                    raw_bytes = np_arr.tobytes()
                    numel = np_arr.size
                    shape = tuple(int(d) for d in target_shape)
                else:
                    np_arr = np.ascontiguousarray(arr)
                    raw_bytes = np_arr.tobytes()
                    numel = np_arr.size
                    shape = tuple(int(d) for d in arr.shape)

                if node.stride is not None:
                    stride = tuple(int(s) for s in node.stride)
                else:
                    # Standard C-contiguous stride
                    st = []
                    acc = 1
                    for d in reversed(shape):
                        st.append(acc)
                        acc *= max(d, 1)
                    stride = tuple(reversed(st))

                storage_marker = _StorageMarker(dtype_name, raw_bytes, numel)

                class _ReducibleTensor:
                    def __reduce__(self):
                        return (
                            _rebuild_tensor_v2,
                            (storage_marker, node.offset, shape, stride, False, OrderedDict()),
                        )

                return _ReducibleTensor()
            if isinstance(node, OrderedDict):
                return OrderedDict((k, _replace_placeholders(v)) for k, v in node.items())
            if isinstance(node, dict):
                return {k: _replace_placeholders(v) for k, v in node.items()}
            if isinstance(node, str) and node == "__OMEGACONF_STUB__":
                return DictConfig({"version": "v2ProPlus"})
            return node

        saved_modules = {k: sys.modules.get(k) for k in ("torch", "torch._utils", "omegaconf")}
        sys.modules["torch"] = torch_mod
        sys.modules["torch._utils"] = torch_utils_mod
        sys.modules["omegaconf"] = omega_mod
        try:
            ready = _replace_placeholders(obj)

            class _Pickler(pickle.Pickler):
                def persistent_id(self, o):
                    if isinstance(o, _StorageMarker):
                        key = str(len(storages))
                        storages.append((key, o.raw_bytes))
                        _, st_name = cls.DTYPE_TO_STORAGE[o.dtype_name]
                        return ("storage", getattr(torch_mod, st_name), key, "cpu", o.numel)
                    return None

            _Pickler(bio, protocol=2).dump(ready)
        finally:
            for k, prev in saved_modules.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    dtype_codes = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int64): "I64",
    }
    header = {}
    body = bytearray()
    offset = 0
    for name, arr in tensors.items():
        c = np.ascontiguousarray(arr)
        raw = c.tobytes()
        header[name] = {
            "dtype": dtype_codes[c.dtype],
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        body.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(body)


def _template_dims(onnx_path: Path) -> dict[str, tuple[int, ...]]:
    m = onnx.load(str(onnx_path), load_external_data=False)
    return {init.name: tuple(int(d) for d in init.dims) for init in m.graph.initializer}


def _make_synthetic_gpt_dict(*, dtype=np.float16, use_lightning_format: bool = False) -> dict:
    """Create a complete synthetic GPT state dict matching all 291 T2S decoder + 4 encoder keys."""
    enc_dims = _template_dims(DATA_DIR / "v2" / "Models" / "t2s_encoder_fp32.onnx")
    dec_dims = _template_dims(DATA_DIR / "v2" / "Models" / "t2s_stage_decoder_fp32.onnx")
    keys_file = (DATA_DIR / "v2" / "Keys" / "t2s_onnx_keys.txt").read_text(encoding="utf-8").splitlines()

    sd = OrderedDict()
    # Encoder GPT keys
    for k, dims in enc_dims.items():
        if k.startswith("encoder."):
            bare = k[len("encoder."):]
            key = f"module.model.{bare}" if use_lightning_format else f"model.{bare}"
            sd[key] = np.full(dims, 0.01, dtype=dtype)

    # T2S decoder keys
    for onnx_key in keys_file:
        onnx_key = onnx_key.strip()
        if not onnx_key:
            continue
        dims = dec_dims[onnx_key]
        mapped = onnx_key.replace("transformer_encoder", "h")
        key = f"module.model.{mapped}" if use_lightning_format else f"model.{mapped}"
        sd[key] = np.full(dims, 0.01, dtype=dtype)

    if use_lightning_format:
        # Mimic a raw PyTorch Lightning checkpoint with OmegaConf config + optimizer tensors
        return {
            "state_dict": sd,
            "hyper_parameters": "__OMEGACONF_STUB__",
            "optimizer_states": [{"dummy": np.zeros((16,), dtype=np.float32)}],
        }
    return {"weight": sd, "config": {"model": {"vocab_size": 1025}}}


def _make_synthetic_sovits_dict(
    arch: str,
    *,
    dtype=np.float16,
    use_training_format: bool = False,
) -> dict:
    """Create a complete synthetic SoVITS state dict for `v2`, `v2Pro`, or `v2ProPlus`."""
    enc_dims = _template_dims(DATA_DIR / "v2" / "Models" / "t2s_encoder_fp32.onnx")
    v2_dims = _template_dims(DATA_DIR / "v2" / "Models" / "vits_fp32.onnx")
    pp_dims = _template_dims(DATA_DIR / "v2ProPlus" / "Models" / "vits_fp32.onnx")
    pe_dims = _template_dims(DATA_DIR / "v2ProPlus" / "Models" / "prompt_encoder_fp32.onnx")

    sd = OrderedDict()
    # Encoder SoVITS keys
    for k, dims in enc_dims.items():
        if k.startswith("vits."):
            sd[k[len("vits."):]] = np.full(dims, 0.01, dtype=dtype)

    if arch == "v2":
        vits_keys = (DATA_DIR / "v2" / "Keys" / "vits_onnx_keys.txt").read_text(encoding="utf-8").splitlines()
        for k in vits_keys:
            k = k.strip()
            if not k:
                continue
            bare = k[len("vq_model."):] if k.startswith("vq_model.") else k
            sd[bare] = np.full(v2_dims[k], 0.01, dtype=dtype)
    elif arch in ("v2Pro", "v2ProPlus"):
        vits_keys = (DATA_DIR / "v2ProPlus" / "Keys" / "vits_weights.txt").read_text(encoding="utf-8").splitlines()
        for k in vits_keys:
            k = k.strip()
            if not k:
                continue
            bare = k[len("vq_model."):] if k.startswith("vq_model.") else k
            if arch == "v2Pro":
                if k == "vq_model.dec.cond.weight":
                    dims = (512, 1024, 1)
                elif k.startswith("vq_model.dec.") and k in v2_dims:
                    dims = v2_dims[k]
                else:
                    dims = pp_dims[k]
            else:
                dims = pp_dims[k]

            out_key = bare
            if use_training_format:
                if out_key.endswith(".weight_g"):
                    out_key = out_key[: -len(".weight_g")] + ".parametrizations.weight.original0"
                elif out_key.endswith(".weight_v"):
                    out_key = out_key[: -len(".weight_v")] + ".parametrizations.weight.original1"
                out_key = f"module.{out_key}"
            sd[out_key] = np.full(dims, 0.01, dtype=dtype)

        pe_keys = (DATA_DIR / "v2ProPlus" / "Keys" / "prompt_encoder_weights.txt").read_text(encoding="utf-8").splitlines()
        for k in pe_keys:
            k = k.strip()
            if not k:
                continue
            out_key = f"module.{k}" if use_training_format else k
            sd[out_key] = np.full(pe_dims[k], 0.01, dtype=dtype)
    else:
        raise ValueError(arch)

    if use_training_format:
        return {"model": sd, "iteration": 12712, "optimizer": {"dummy": np.zeros((8,), dtype=np.float32)}}
    return {"weight": sd, "config": {"model": {"version": arch}}}


# ---------------------------------------------------------------------------
# Unit & Integration Tests
# ---------------------------------------------------------------------------

class TestZeroPyTorchCheckpointLoaderAndInspector:
    def test_bfloat16_and_strided_tensors_and_magic_headers(self, tmp_path):
        # Verify exact bfloat16 conversion and non-contiguous transposed stride reading without torch
        bf16_vals = np.array([[1.5, -2.25, 0.0], [3.5, -0.5, 8.0]], dtype=np.float32)
        base_2x3 = np.arange(6, dtype=np.float32).reshape(2, 3)
        # Store as (3, 2) transposed view with stride (1, 3) over flattened 2x3 buffer
        pth = tmp_path / "bf16_strided.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            pth,
            {
                "weight": {
                    "bf16_w": ("__raw_tensor__", bf16_vals, "bfloat16", None),
                    "transposed_w": ("__raw_tensor__", (base_2x3, (3, 2)), "float32", (1, 3)),
                }
            },
            header_magic=b"06",
        )

        # Ensure file really starts with GPT-SoVITS v2ProPlus magic b"06"
        assert pth.read_bytes()[:2] == b"06"

        with load_state_dict.open_checkpoint(str(pth)) as arc:
            assert arc.header_magic == b"06"
            sd = load_state_dict.extract_sovits_state_dict(arc.payload)
            got_bf16 = load_state_dict.tensor_to_numpy(sd["bf16_w"], dtype=np.float32)
            got_t = load_state_dict.tensor_to_numpy(sd["transposed_w"], dtype=np.float32)

        np.testing.assert_allclose(got_bf16, bf16_vals, atol=1e-2)
        np.testing.assert_array_equal(got_t, base_2x3.T)

    def test_v3_and_v1_checkpoints_are_cleanly_rejected_with_clear_reason(self, tmp_path):
        v3_pth = tmp_path / "model_v3.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            v3_pth,
            {"weight": {"cfm.estimator.weight": np.zeros((4, 4), dtype=np.float16)}},
            header_magic=b"03",
        )
        info_v3 = Converter.inspect_checkpoint(str(v3_pth))
        assert info_v3["model_type"] == "v3"
        assert info_v3["supported"] is False
        assert "v3" in info_v3["reason"]

        v1_pth = tmp_path / "model_v1.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            v1_pth,
            {"weight": {"enc_p.text_embedding.weight": np.zeros((322, 192), dtype=np.float16)}},
            header_magic=b"PK",
        )
        info_v1 = Converter.inspect_checkpoint(str(v1_pth))
        assert info_v1["model_type"] == "v1"
        assert info_v1["supported"] is False


class TestEndToEndMultiArchitectureConversion:
    @pytest.mark.parametrize(
        "arch,magic,lightning,training_pth",
        [
            ("v2ProPlus", b"06", False, False),
            ("v2ProPlus", b"06", True, True),  # Lightning .ckpt + raw training G_*.pth with parametrizations!
            ("v2Pro", b"05", False, False),
            ("v2", b"00", False, False),
        ],
    )
    def test_convert_v2_v2pro_v2proplus_zero_pytorch_and_verify_ort(
        self, tmp_path, arch, magic, lightning, training_pth
    ):
        ckpt_path = tmp_path / f"{arch}.ckpt"
        pth_path = tmp_path / f"{arch}.pth"
        out_dir = tmp_path / f"out_{arch}"

        _PicklableTorchZipBuilder.write_zip_checkpoint(
            ckpt_path,
            _make_synthetic_gpt_dict(dtype=np.float16, use_lightning_format=lightning),
            header_magic=b"PK",
        )
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            pth_path,
            _make_synthetic_sovits_dict(arch, dtype=np.float16, use_training_format=training_pth),
            header_magic=magic,
            compress=(arch == "v2ProPlus" and not lightning),
        )

        # Prove content-based detection works regardless of old 150 MB file-size heuristic:
        # compressed v2ProPlus and uncompressed v2Pro are both < 150 MB yet must NOT be misclassified as v2!
        if arch == "v2Pro" or (arch == "v2ProPlus" and not lightning):
            assert pth_path.stat().st_size < 150 * 1024 * 1024

        info = Internal.inspect_checkpoint(pth_path, ckpt_path)
        assert info["model_type"] == arch
        assert info["supported"] is True

        res = Internal.convert_to_onnx(ckpt_path, pth_path, out_dir, verify=True, verify_ort=True)
        assert res["status"] == "success"
        assert res["model_type"] == arch
        assert res["verified"] is True
        assert res["ort_verified"] is True
        assert (out_dir / "model_meta.json").is_file()

        # For v2Pro, also confirm actual ORT VITS inference executes with adapted 512-ch / k=16 decoder!
        if arch == "v2Pro":
            vits_sess = load_session_with_fp16_conversion(
                str(out_dir / "vits_fp32.onnx"),
                str(out_dir / "vits_fp16.bin"),
                ["CPUExecutionProvider"],
                role="vits",
            )
            audio = vits_sess.run(
                None,
                {
                    "text_seq": np.array([[1, 2, 3, 4]], dtype=np.int64),
                    "pred_semantic": np.array([[[5, 6, 7, 8]]], dtype=np.int64),
                    "ge": np.zeros((1, 1024, 1), dtype=np.float32),
                    "ge_advanced": np.zeros((1, 512, 1), dtype=np.float32),
                },
            )[0]
            assert audio.ndim == 1 and audio.size > 0

    def test_convert_safetensors_checkpoints_zero_pytorch(self, tmp_path):
        ckpt_st = tmp_path / "gpt_e14.safetensors"
        pth_st = tmp_path / "sovits_e8.safetensors"
        out_dir = tmp_path / "out_st"

        _write_safetensors(ckpt_st, _make_synthetic_gpt_dict(dtype=np.float16)["weight"])
        _write_safetensors(pth_st, _make_synthetic_sovits_dict("v2ProPlus", dtype=np.float16)["weight"])

        res = Internal.convert_to_onnx(ckpt_st, pth_st, out_dir, verify=True, verify_ort=False)
        assert res["model_type"] == "v2ProPlus"
        assert res["verified"] is True
        assert (out_dir / "prompt_encoder_fp32.onnx").is_file()

    def test_failed_conversion_never_deletes_existing_output_dir(self, tmp_path):
        out_dir = tmp_path / "existing_dir"
        out_dir.mkdir()
        keep_file = out_dir / "precious_user_file.txt"
        keep_file.write_text("do not delete me", encoding="utf-8")

        bad_ckpt = tmp_path / "bad.ckpt"
        bad_pth = tmp_path / "bad.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(bad_ckpt, {"weight": {"model.missing": np.zeros((2,), dtype=np.float16)}})
        _PicklableTorchZipBuilder.write_zip_checkpoint(bad_pth, _make_synthetic_sovits_dict("v2ProPlus", dtype=np.float16))

        with pytest.raises(ValueError):
            Internal.convert_to_onnx(bad_ckpt, bad_pth, out_dir)

        assert keep_file.is_file()
        assert keep_file.read_text(encoding="utf-8") == "do not delete me"


class TestHuggingFaceAzurLaneLayoutCLIAndFastAPI:
    def test_hf_url_parsing_and_nested_azurlane_repo_conversion(self, tmp_path, monkeypatch):
        # 1. URL parsing across standard HF, mirror, tree, blob, and hf:// forms
        src1 = HubDiscovery.parse_hf_source("https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus")
        assert src1.repo_id == "Moear/AzurLane-GPT-SoVITS-v2ProPlus"
        assert src1.revision is None and src1.subpath is None

        src2 = HubDiscovery.parse_hf_source(
            "https://hf-mirror.com/Moear/AzurLane-GPT-SoVITS-v2ProPlus/blob/main/all-characters/s1/azur-lane-all-v2proplus-20261119-e12.ckpt"
        )
        assert src2.repo_id == "Moear/AzurLane-GPT-SoVITS-v2ProPlus"
        assert src2.revision == "main"
        assert src2.subpath == "all-characters/s1/azur-lane-all-v2proplus-20261119-e12.ckpt"

        # 2. Build local mock mirror of exact Moear/AzurLane-GPT-SoVITS-v2ProPlus directory structure
        repo_dir = tmp_path / "azurlane_mirror"
        ckpt_e12 = repo_dir / "all-characters" / "s1" / "azur-lane-all-v2proplus-20261119-e12.ckpt"
        ckpt_e14 = repo_dir / "all-characters" / "s1" / "azur-lane-all-v2proplus-20261119-e14.ckpt"
        pth_e8 = repo_dir / "all-characters" / "s2" / "azur-lane-all-v2proplus-20261119_e8_s12712.pth"
        _PicklableTorchZipBuilder.write_zip_checkpoint(ckpt_e12, _make_synthetic_gpt_dict(dtype=np.float16))
        _PicklableTorchZipBuilder.write_zip_checkpoint(ckpt_e14, _make_synthetic_gpt_dict(dtype=np.float16))
        _PicklableTorchZipBuilder.write_zip_checkpoint(
            pth_e8, _make_synthetic_sovits_dict("v2ProPlus", dtype=np.float16), header_magic=b"06"
        )

        # Write matching SHA256SUMS
        sha_lines = []
        for rel, fp in [
            ("all-characters/s1/azur-lane-all-v2proplus-20261119-e12.ckpt", ckpt_e12),
            ("all-characters/s1/azur-lane-all-v2proplus-20261119-e14.ckpt", ckpt_e14),
            ("all-characters/s2/azur-lane-all-v2proplus-20261119_e8_s12712.pth", pth_e8),
        ]:
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            sha_lines.append(f"{digest}  {rel}")
        sums_file = repo_dir / "SHA256SUMS"
        sums_file.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

        remote_files = [
            "README.md",
            "SHA256SUMS",
            "neiroha-all-characters.zip",
            "demos/all-nagato-ja-gpt12-sovits08.wav",
            "all-characters/s1/azur-lane-all-v2proplus-20261119-e12.ckpt",
            "all-characters/s1/azur-lane-all-v2proplus-20261119-e14.ckpt",
            "all-characters/s2/azur-lane-all-v2proplus-20261119_e8_s12712.pth",
        ]

        # 3. Recursive local directory discovery (also powers GUI ConverterWidget!)
        found_ckpt, found_pth = find_ckpt_and_pth(str(repo_dir))
        assert os.path.basename(found_ckpt) == "azur-lane-all-v2proplus-20261119-e14.ckpt"  # highest epoch
        assert os.path.basename(found_pth) == "azur-lane-all-v2proplus-20261119_e8_s12712.pth"

        found_jp_ckpt, _ = find_ckpt_and_pth(str(repo_dir), ckpt_filter="e12")
        assert os.path.basename(found_jp_ckpt) == "azur-lane-all-v2proplus-20261119-e12.ckpt"

        # 4. Mock HfApi + hf_hub_download to verify selective download (only chosen pair + SHA256SUMS!)
        downloaded = []

        class _FakeHfApi:
            def __init__(self, token=None):
                pass

            def list_repo_files(self, repo_id, revision=None, repo_type="model"):
                assert repo_id == "Moear/AzurLane-GPT-SoVITS-v2ProPlus"
                return list(remote_files)

        def _fake_download(repo_id, filename, **kwargs):
            downloaded.append(filename)
            return str(repo_dir / filename)

        monkeypatch.setattr(HubDiscovery, "HfApi", _FakeHfApi)
        monkeypatch.setattr(HubDiscovery, "hf_hub_download", _fake_download)

        listing = Internal.list_hf_checkpoints("https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus")
        assert len(listing["ckpt_files"]) == 2
        assert len(listing["pth_files"]) == 1
        assert listing["recommended_pair"]["ckpt_file"].endswith("e14.ckpt")
        assert "neiroha-all-characters.zip" in listing["preset_archives"]

        hf_out = tmp_path / "azurlane_zh_onnx"
        res = Internal.convert_from_huggingface(
            "https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus",
            output_dir=hf_out,
            ckpt_filter="e12",
            verify=True,
        )
        assert res["model_type"] == "v2ProPlus"
        assert res["checksum_verified"] is True
        assert res["source_remote_ckpt"].endswith("e12.ckpt")
        # Confirm e14.ckpt and neiroha-all-characters.zip were NOT downloaded!
        assert not any("e14.ckpt" in f or "neiroha" in f for f in downloaded)

        # 5. CLI tests (--inspect, --hf --list, --dir)
        assert cli_main(["--inspect", str(pth_e8), "--ckpt", str(ckpt_e14)]) == 0
        assert cli_main(["--hf", "https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus", "--list", "--json"]) == 0
        cli_out = tmp_path / "cli_out"
        assert cli_main(["--dir", str(repo_dir), "--ckpt-filter", "e14", "-o", str(cli_out), "--json"]) == 0
        assert (cli_out / "prompt_encoder_fp32.onnx").is_file()

        # 6. FastAPI endpoints (/v1/convert/hf, /v1/convert/inspect, /v1/convert)
        monkeypatch.delenv("GENIE_API_KEY", raising=False)
        monkeypatch.delenv("GENIE_API_KEYS", raising=False)
        client = TestClient(Server.app)

        r_list = client.get("/v1/convert/hf", params={"repo": "https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus"})
        assert r_list.status_code == 200
        assert r_list.json()["repo_id"] == "Moear/AzurLane-GPT-SoVITS-v2ProPlus"

        r_insp = client.post("/v1/convert/inspect", json={"pth_path": str(pth_e8), "ckpt_path": str(ckpt_e12)})
        assert r_insp.status_code == 200
        assert r_insp.json()["model_type"] == "v2ProPlus"

        api_out = tmp_path / "api_out"
        r_conv = client.post(
            "/v1/convert",
            json={
                "hf_repo": "https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus",
                "ckpt_filter": "e14",
                "output_dir": str(api_out),
            },
        )
        assert r_conv.status_code == 200
        assert r_conv.json()["model_type"] == "v2ProPlus"
        assert (api_out / "vits_fp16.bin").is_file()
