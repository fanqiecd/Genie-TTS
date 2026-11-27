"""Unified, zero-PyTorch GPT-SoVITS -> Genie ONNX model converter.

Supports:
- Content-based auto-detection of `v2`, `v2Pro`, and `v2ProPlus` (no longer fooled by FP16 < 150 MB `.pth` files!).
- Direct conversion from local `.ckpt`/`.pth`/`.safetensors` files, recursive local directories (`s1/` + `s2/`),
  or HuggingFace repositories (such as `https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus`).
- Post-conversion structural integrity verification and optional ONNX Runtime session load verification.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any, Dict, List, Mapping, Optional

import onnx

from .HubDiscovery import (
    download_hf_checkpoint_pair,
    find_checkpoints_in_dir,
    list_hf_checkpoints,
)
from .load_state_dict import (
    detect_sovits_architecture,
    extract_gpt_state_dict,
    extract_sovits_state_dict,
    inspect_checkpoint,
    open_checkpoint,
)
from .v2.Converter import convert as convert_v2
from .v2ProPlus.Converter import convert as convert_v2pp
from .v4.Converter import convert as convert_v4v5, convert_vocoder

logger = logging.getLogger(__name__)

CONVERTER_VERSION = "2.2.0"

REQUIRED_BASE_FILES = (
    "t2s_encoder_fp32.bin",
    "t2s_encoder_fp32.onnx",
    "t2s_first_stage_decoder_fp32.onnx",
    "t2s_shared_fp16.bin",
    "t2s_stage_decoder_fp32.onnx",
    "vits_fp16.bin",
    "vits_fp32.onnx",
)

REQUIRED_V2PRO_FILES = (
    "prompt_encoder_fp16.bin",
    "prompt_encoder_fp32.onnx",
)

REQUIRED_V4V5_FILES = (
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
    "model_config.json",
)

V4V5_MODEL_TYPES = frozenset({"v4", "v5dev", "v5turbo"})

_MODEL_TYPE_CANONICAL = {
    "v2": "v2",
    "v2pro": "v2Pro",
    "v2proplus": "v2ProPlus",
    "v2pp": "v2ProPlus",
    "v4": "v4",
    "v5": "v5turbo",
    "v5dev": "v5dev",
    "v5turbo": "v5turbo",
}


def verify_converted_dir(output_dir: str, *, verify_ort: bool = False) -> Dict[str, Any]:
    """Validate all ONNX/BIN artifacts and external-data offsets in a converted directory."""
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Converted directory does not exist: {output_dir}")

    existing = set(os.listdir(output_dir))
    is_v4v5 = "cfm_dit_fp32.onnx" in existing or "model_config.json" in existing

    if is_v4v5:
        missing = [f for f in REQUIRED_V4V5_FILES if f not in existing]
        if missing:
            raise RuntimeError(f"Converted V4/V5 model directory '{output_dir}' is missing files: {missing}")
        has_prompt_enc = False
        has_bundled_vocoder = "vocoder_fp32.onnx" in existing and "vocoder_fp16.bin" in existing
        onnx_to_bin = [
            ("t2s_encoder_fp32.onnx", "t2s_encoder_fp32.bin", 1),
            ("t2s_first_stage_decoder_fp32.onnx", "t2s_shared_fp16.bin", 2),
            ("t2s_stage_decoder_fp32.onnx", "t2s_shared_fp16.bin", 2),
            ("v4_ref_enc_fp32.onnx", "v4_ref_enc_fp16.bin", 2),
            ("v4_encp_fp32.onnx", "v4_encp_fp16.bin", 2),
            ("cfm_cond_fp32.onnx", "cfm_cond_fp16.bin", 2),
            ("cfm_dit_fp32.onnx", "cfm_dit_fp16.bin", 2),
        ]
        if has_bundled_vocoder:
            onnx_to_bin.append(("vocoder_fp32.onnx", "vocoder_fp16.bin", 2))
    else:
        missing = [f for f in REQUIRED_BASE_FILES if f not in existing]
        if missing:
            raise RuntimeError(f"Converted model directory '{output_dir}' is missing base files: {missing}")

        has_prompt_enc = "prompt_encoder_fp32.onnx" in existing or "prompt_encoder_fp16.bin" in existing
        has_bundled_vocoder = False
        if has_prompt_enc:
            missing_pp = [f for f in REQUIRED_V2PRO_FILES if f not in existing]
            if missing_pp:
                raise RuntimeError(f"Converted v2Pro/v2ProPlus directory is missing: {missing_pp}")

        onnx_to_bin = [
            ("t2s_encoder_fp32.onnx", "t2s_encoder_fp32.bin", 1),
            ("t2s_first_stage_decoder_fp32.onnx", "t2s_shared_fp16.bin", 2),
            ("t2s_stage_decoder_fp32.onnx", "t2s_shared_fp16.bin", 2),
            ("vits_fp32.onnx", "vits_fp16.bin", 2),
        ]
        if has_prompt_enc:
            onnx_to_bin.append(("prompt_encoder_fp32.onnx", "prompt_encoder_fp16.bin", 2))

    checked_tensors = 0
    for onnx_name, bin_name, fp32_to_bin_divisor in onnx_to_bin:
        onnx_path = os.path.join(output_dir, onnx_name)
        bin_path = os.path.join(output_dir, bin_name)
        bin_size = os.path.getsize(bin_path)
        if bin_size <= 0:
            raise RuntimeError(f"Generated weight file '{bin_name}' is empty.")

        proto = onnx.load(onnx_path, load_external_data=False)
        for init in proto.graph.initializer:
            if init.data_location != onnx.TensorProto.EXTERNAL:
                continue
            ext_map = {e.key: e.value for e in init.external_data}
            offset = int(ext_map.get("offset", "0"))
            length = int(ext_map.get("length", "0"))
            if fp32_to_bin_divisor == 2 and (offset % 2 != 0 or length % 2 != 0):
                raise RuntimeError(f"Unaligned FP16 external tensor '{init.name}' in '{onnx_name}'.")
            end_in_bin = (offset + length) // fp32_to_bin_divisor
            if end_in_bin > bin_size:
                raise RuntimeError(
                    f"External tensor '{init.name}' in '{onnx_name}' exceeds '{bin_name}' size "
                    f"({end_in_bin} > {bin_size})."
                )
            checked_tensors += 1

    ort_verified = False
    if verify_ort:
        import onnxruntime as ort
        from ..ModelManager import load_session_with_fp16_conversion

        providers = ["CPUExecutionProvider"]
        ort.InferenceSession(os.path.join(output_dir, "t2s_encoder_fp32.onnx"), providers=providers)
        load_session_with_fp16_conversion(
            os.path.join(output_dir, "t2s_first_stage_decoder_fp32.onnx"),
            os.path.join(output_dir, "t2s_shared_fp16.bin"),
            providers,
            role="t2s_first",
        )
        load_session_with_fp16_conversion(
            os.path.join(output_dir, "t2s_stage_decoder_fp32.onnx"),
            os.path.join(output_dir, "t2s_shared_fp16.bin"),
            providers,
            role="t2s_stage",
        )
        if is_v4v5:
            load_session_with_fp16_conversion(
                os.path.join(output_dir, "v4_ref_enc_fp32.onnx"),
                os.path.join(output_dir, "v4_ref_enc_fp16.bin"),
                providers,
                role="v4_ref_enc",
            )
            load_session_with_fp16_conversion(
                os.path.join(output_dir, "v4_encp_fp32.onnx"),
                os.path.join(output_dir, "v4_encp_fp16.bin"),
                providers,
                role="v4_encp",
            )
            load_session_with_fp16_conversion(
                os.path.join(output_dir, "cfm_cond_fp32.onnx"),
                os.path.join(output_dir, "cfm_cond_fp16.bin"),
                providers,
                role="cfm_cond",
            )
            load_session_with_fp16_conversion(
                os.path.join(output_dir, "cfm_dit_fp32.onnx"),
                os.path.join(output_dir, "cfm_dit_fp16.bin"),
                providers,
                role="cfm_dit",
            )
            if has_bundled_vocoder:
                load_session_with_fp16_conversion(
                    os.path.join(output_dir, "vocoder_fp32.onnx"),
                    os.path.join(output_dir, "vocoder_fp16.bin"),
                    providers,
                    role="vocoder",
                )
        else:
            load_session_with_fp16_conversion(
                os.path.join(output_dir, "vits_fp32.onnx"),
                os.path.join(output_dir, "vits_fp16.bin"),
                providers,
                role="vits",
            )
            if has_prompt_enc:
                load_session_with_fp16_conversion(
                    os.path.join(output_dir, "prompt_encoder_fp32.onnx"),
                    os.path.join(output_dir, "prompt_encoder_fp16.bin"),
                    providers,
                    role="prompt_encoder",
                )
        ort_verified = True

    artifact_files = sorted(
        f for f in os.listdir(output_dir) if f.endswith((".onnx", ".bin")) and os.path.isfile(os.path.join(output_dir, f))
    )
    total_size = sum(os.path.getsize(os.path.join(output_dir, f)) for f in artifact_files)
    return {
        "valid": True,
        "checked_tensors": checked_tensors,
        "ort_verified": ort_verified,
        "files": artifact_files,
        "total_size_bytes": total_size,
    }


def convert(
    torch_ckpt_path: str,
    torch_pth_path: str,
    output_dir: str,
    *,
    model_type: str = "auto",
    verify: bool = True,
    verify_ort: bool = False,
    base_model_path: Optional[str] = None,
    vocoder_pth_path: Optional[str] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert GPT-SoVITS `.ckpt` + `.pth` (or `.safetensors`) to Genie ONNX (`v2`, `v2Pro`, `v2ProPlus`, `v4`, `v5dev`, `v5turbo`).

    Uses content-based weight inspection (never relies on brittle file-size thresholds) and requires no PyTorch
    for standard PyTorch ZIP or `.safetensors` checkpoints (including V4/V5 LoRA auto-merging).
    """
    torch_ckpt_path = os.fspath(torch_ckpt_path)
    torch_pth_path = os.fspath(torch_pth_path)
    output_dir = os.fspath(output_dir)
    v4v5_manifest: Optional[Dict[str, Any]] = None

    with open_checkpoint(torch_ckpt_path) as ckpt_arc, open_checkpoint(torch_pth_path) as pth_arc:
        ckpt_sd = extract_gpt_state_dict(ckpt_arc.payload)
        pth_sd = extract_sovits_state_dict(pth_arc.payload)
        cfg = pth_arc.payload.get("config") if isinstance(pth_arc.payload, Mapping) else None
        detected = detect_sovits_architecture(
            pth_sd,
            header_magic=pth_arc.header_magic,
            config=cfg,
            payload=pth_arc.payload,
            file_path=torch_pth_path,
        )

        req_type = model_type.strip().lower()
        if req_type == "auto":
            if not detected["supported"]:
                raise ValueError(
                    f"Unsupported model architecture '{detected['model_type']}': "
                    f"{detected.get('reason') or 'Only v2, v2Pro, v2ProPlus, v4, v5dev, and v5turbo are supported.'}"
                )
            resolved_type = detected["model_type"]
        else:
            resolved_type = _MODEL_TYPE_CANONICAL.get(req_type)
            if resolved_type is None:
                raise ValueError(
                    f"Invalid model_type '{model_type}'. Expected one of: auto, v2, v2Pro, v2ProPlus, v4, v5dev, v5turbo."
                )

        logger.info(
            "Converting checkpoint pair -> %s (detected=%s, target=%s, pth_dtype=%s, lora=%s)",
            output_dir,
            detected["model_type"],
            resolved_type,
            detected.get("dtype"),
            detected.get("is_lora", False),
        )

        if resolved_type == "v2":
            convert_v2(
                torch_ckpt_path,
                torch_pth_path,
                output_dir,
                ckpt_state_dict=ckpt_sd,
                pth_state_dict=pth_sd,
            )
        elif resolved_type in V4V5_MODEL_TYPES:
            v4v5_manifest = convert_v4v5(
                torch_ckpt_path,
                torch_pth_path,
                output_dir,
                model_type=resolved_type,
                ckpt_state_dict=ckpt_sd,
                pth_state_dict=pth_sd,
                pth_payload=pth_arc.payload,
                pth_header_magic=pth_arc.header_magic,
                base_model_path=base_model_path,
                vocoder_pth_path=vocoder_pth_path,
            )
        else:
            convert_v2pp(
                torch_ckpt_path,
                torch_pth_path,
                output_dir,
                model_type=resolved_type,
                ckpt_state_dict=ckpt_sd,
                pth_state_dict=pth_sd,
            )

    verification = (
        verify_converted_dir(output_dir, verify_ort=verify_ort)
        if (verify or verify_ort)
        else {"valid": True, "checked_tensors": 0, "ort_verified": False}
    )

    artifact_files = sorted(
        f for f in os.listdir(output_dir) if f.endswith((".onnx", ".bin")) and os.path.isfile(os.path.join(output_dir, f))
    )
    total_size = sum(os.path.getsize(os.path.join(output_dir, f)) for f in artifact_files)

    result: Dict[str, Any] = {
        "status": "success",
        "model_type": resolved_type,
        "detected_architecture": detected["model_type"],
        "sample_rate": 48000 if resolved_type in V4V5_MODEL_TYPES else 32000,
        "output_dir": os.path.abspath(output_dir),
        "source_ckpt": os.path.abspath(torch_ckpt_path),
        "source_pth": os.path.abspath(torch_pth_path),
        "files": artifact_files,
        "total_size_bytes": total_size,
        "verified": bool(verification.get("valid")),
        "ort_verified": bool(verification.get("ort_verified")),
        "checked_tensors": int(verification.get("checked_tensors", 0)),
        "converter_version": CONVERTER_VERSION,
        "converted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if v4v5_manifest is not None:
        result["lora_merged"] = v4v5_manifest.get("lora_merged", False)
        result["vocoder_version"] = v4v5_manifest.get("vocoder_version")
        result["vocoder_bundled"] = v4v5_manifest.get("vocoder_bundled", False)
    if extra_metadata:
        result.update(dict(extra_metadata))

    meta_path = os.path.join(output_dir, "model_meta.json")
    try:
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
    except OSError as exc:
        logger.warning("Failed to write model_meta.json: %s", exc)

    return result


def convert_directory(
    source_dir: str,
    output_dir: str,
    *,
    ckpt_filter: Optional[str] = None,
    pth_filter: Optional[str] = None,
    recursive: bool = True,
    model_type: str = "auto",
    verify: bool = True,
    verify_ort: bool = False,
    base_model_path: Optional[str] = None,
    vocoder_pth_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Discover `.ckpt` + `.pth` recursively inside `source_dir` (e.g. `all-characters/s1` + `s2`) and convert."""
    ckpt_path, pth_path = find_checkpoints_in_dir(
        source_dir,
        recursive=recursive,
        ckpt_filter=ckpt_filter,
        pth_filter=pth_filter,
    )
    if not ckpt_path:
        raise FileNotFoundError(
            f"No matching GPT (.ckpt) checkpoint found in '{source_dir}' (ckpt_filter={ckpt_filter!r})."
        )
    if not pth_path:
        raise FileNotFoundError(
            f"No matching SoVITS (.pth) checkpoint found in '{source_dir}' (pth_filter={pth_filter!r})."
        )
    return convert(
        ckpt_path,
        pth_path,
        output_dir,
        model_type=model_type,
        verify=verify,
        verify_ort=verify_ort,
        base_model_path=base_model_path,
        vocoder_pth_path=vocoder_pth_path,
        extra_metadata={"source_dir": os.path.abspath(source_dir)},
    )


def convert_from_huggingface(
    repo_id_or_url: str,
    output_dir: str,
    *,
    ckpt_filter: Optional[str] = None,
    pth_filter: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    model_type: str = "auto",
    verify: bool = True,
    verify_ort: bool = False,
    verify_checksum: bool = True,
    base_model_path: Optional[str] = None,
    vocoder_pth_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Download ONLY the selected `.ckpt` + `.pth` pair from a HuggingFace repo and convert to Genie ONNX."""
    dl = download_hf_checkpoint_pair(
        repo_id_or_url,
        ckpt_filter=ckpt_filter,
        pth_filter=pth_filter,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
        verify_checksum=verify_checksum,
    )
    return convert(
        dl["local_ckpt"],
        dl["local_pth"],
        output_dir,
        model_type=model_type,
        verify=verify,
        verify_ort=verify_ort,
        base_model_path=base_model_path,
        vocoder_pth_path=vocoder_pth_path,
        extra_metadata={
            "source_hf_repo": dl["repo_id"],
            "source_hf_revision": dl["revision"],
            "source_remote_ckpt": dl["remote_ckpt"],
            "source_remote_pth": dl["remote_pth"],
            "checksum_verified": dl["checksum_verified"],
        },
    )


__all__ = [
    "convert",
    "convert_directory",
    "convert_from_huggingface",
    "convert_vocoder",
    "verify_converted_dir",
    "inspect_checkpoint",
    "list_hf_checkpoints",
]
