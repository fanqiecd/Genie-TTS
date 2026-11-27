"""Zero-PyTorch converter orchestrator for GPT-SoVITS V4 and V5 (`v5dev`, `v5turbo`)."""

from __future__ import annotations

import contextlib
import importlib.resources
import json
import logging
import os
import shutil
import tempfile
from typing import Any, Dict, Mapping, Optional

from ...Utils.Constants import PACKAGE_NAME
from ..load_state_dict import (
    extract_gpt_state_dict,
    extract_lora_rank,
    extract_sovits_state_dict,
    is_lora_state_dict,
    merge_lora_state_dict,
    open_checkpoint,
)
from ..v2.Converter import (
    ENCODER_RESOURCE_PATH,
    FIRST_STAGE_DECODER_RESOURCE_PATH,
    STAGE_DECODER_RESOURCE_PATH,
    T2S_KEYS_RESOURCE_PATH,
    VITS_RESOURCE_PATH,
)
from ..v2.EncoderConverter import EncoderConverter
from ..v2.T2SConverter import T2SModelConverter
from .GraphBuilder import (
    build_cfm_dit_models,
    build_hifigan_vocoder_model,
    build_ref_enc_and_encp_models,
)

logger = logging.getLogger(__name__)

UPSTREAM_PRETRAINED_HF_REPO = "lj1995/GPT-SoVITS"

PRETRAINED_BASE_FILES: Dict[str, str] = {
    "v4": "gsv-v4-pretrained/s2Gv4.pth",
    "v5dev": "gsv-v5-pretrained/s2Gv5dev.pth",
    "v5turbo": "gsv-v5-pretrained/s2Gv5turbo.pth",
}

PRETRAINED_VOCODER_FILES: Dict[str, str] = {
    "v4": "gsv-v4-pretrained/vocoder.pth",
    "v5": "gsv-v5-pretrained/vocoder.pth",
}

DEFAULT_CFM_HYPERPARAMS: Dict[str, Dict[str, Any]] = {
    "v4": {
        "sample_rate": 48000,
        "vocoder_version": "v4",
        "use_step_embedding": True,
        "default_sample_steps": 8,
        "default_cfg_rate": 0.0,
        "noise_temperature": 1.0,
    },
    "v5dev": {
        "sample_rate": 48000,
        "vocoder_version": "v5",
        "use_step_embedding": False,
        "default_sample_steps": 32,
        "default_cfg_rate": 1.30,
        "noise_temperature": 0.875,
    },
    "v5turbo": {
        "sample_rate": 48000,
        "vocoder_version": "v5",
        "use_step_embedding": False,
        "default_sample_steps": 4,
        "default_cfg_rate": 0.0,
        "noise_temperature": 0.875,
    },
}


def _commit_staged_files(staging_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(staging_dir):
        src = os.path.join(staging_dir, fname)
        dst = os.path.join(output_dir, fname)
        if os.path.isfile(src):
            shutil.move(src, dst)


def resolve_or_download_base_model(model_type: str, base_model_path: Optional[str] = None) -> str:
    """Resolve a local V4/V5 base pretrained `.pth` for LoRA merging, or download it from HF."""
    if base_model_path:
        resolved = os.fspath(base_model_path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Specified base model checkpoint not found: {resolved}")
        return resolved

    env_key = f"GENIE_{model_type.upper()}_BASE_PTH"
    env_path = os.getenv(env_key, "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path

    rel_file = PRETRAINED_BASE_FILES.get(model_type)
    if not rel_file:
        raise ValueError(f"No known pretrained base model for architecture '{model_type}'.")

    from huggingface_hub import hf_hub_download

    logger.info("Downloading %s pretrained base weights (%s/%s) for LoRA merging...", model_type, UPSTREAM_PRETRAINED_HF_REPO, rel_file)
    return hf_hub_download(repo_id=UPSTREAM_PRETRAINED_HF_REPO, filename=rel_file, repo_type="model")


def convert_vocoder(
    vocoder_pth_path: str,
    output_dir: str,
) -> str:
    """Convert an upstream GPT-SoVITS V4/V5 48kHz HiFi-GAN `vocoder.pth` to Genie ONNX (zero PyTorch)."""
    os.makedirs(output_dir, exist_ok=True)
    with open_checkpoint(os.fspath(vocoder_pth_path)) as arc:
        sd = extract_sovits_state_dict(arc.payload)
        with tempfile.TemporaryDirectory(prefix="genie_vocoder_stage_") as staging_dir:
            build_hifigan_vocoder_model(sd, staging_dir)
            _commit_staged_files(staging_dir, output_dir)
    onnx_path = os.path.join(output_dir, "vocoder_fp32.onnx")
    logger.info("Converted 48kHz HiFi-GAN vocoder -> %s", os.path.abspath(onnx_path))
    return onnx_path


def convert(
    torch_ckpt_path: str,
    torch_pth_path: str,
    output_dir: str,
    *,
    model_type: str,
    ckpt_state_dict: Optional[Mapping[str, Any]] = None,
    pth_state_dict: Optional[Mapping[str, Any]] = None,
    pth_payload: Any = None,
    pth_header_magic: bytes = b"PK",
    base_model_path: Optional[str] = None,
    vocoder_pth_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert GPT-SoVITS V4, V5dev, or V5turbo `.ckpt` + `.pth` (full or LoRA) to Genie ONNX."""
    if model_type not in DEFAULT_CFM_HYPERPARAMS:
        raise ValueError(f"Unsupported V4/V5 model_type '{model_type}'. Expected one of: v4, v5dev, v5turbo.")

    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        logger.warning("The output directory %s is not empty; converted files will overwrite existing targets.", output_dir)

    hparams = dict(DEFAULT_CFM_HYPERPARAMS[model_type])
    lora_merged = False
    lora_rank: Optional[int] = None

    with contextlib.ExitStack() as stack:
        files = importlib.resources.files(PACKAGE_NAME)

        def enter(p: str) -> str:
            return str(stack.enter_context(importlib.resources.as_file(files.joinpath(p))))

        encoder_onnx_path = enter(ENCODER_RESOURCE_PATH)
        stage_decoder_path = enter(STAGE_DECODER_RESOURCE_PATH)
        first_stage_decoder_path = enter(FIRST_STAGE_DECODER_RESOURCE_PATH)
        v2_vits_template_path = enter(VITS_RESOURCE_PATH)
        t2s_keys_path = enter(T2S_KEYS_RESOURCE_PATH)

        if ckpt_state_dict is None:
            ckpt_arc = stack.enter_context(open_checkpoint(torch_ckpt_path))
            ckpt_state_dict = extract_gpt_state_dict(ckpt_arc.payload)

        if pth_state_dict is None:
            pth_arc = stack.enter_context(open_checkpoint(torch_pth_path))
            pth_payload = pth_arc.payload
            pth_header_magic = pth_arc.header_magic
            pth_state_dict = extract_sovits_state_dict(pth_arc.payload)

        effective_pth_sd: Mapping[str, Any] = pth_state_dict
        if is_lora_state_dict(pth_state_dict, payload=pth_payload, header_magic=pth_header_magic):
            lora_rank = extract_lora_rank(pth_payload, pth_state_dict)
            resolved_base = resolve_or_download_base_model(model_type, base_model_path=base_model_path)
            base_arc = stack.enter_context(open_checkpoint(resolved_base))
            base_sd = extract_sovits_state_dict(base_arc.payload)
            effective_pth_sd = merge_lora_state_dict(base_sd, pth_state_dict, lora_rank=lora_rank)
            lora_merged = True

        staging_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix=f"genie_{model_type}_stage_"))

        # 1. Reuse standard V2 T2S decoder & encoder converters (100% identical s1v3 architecture!)
        t2s_conv = T2SModelConverter(
            torch_ckpt_path=torch_ckpt_path,
            stage_decoder_onnx_path=stage_decoder_path,
            first_stage_decoder_onnx_path=first_stage_decoder_path,
            key_list_file=t2s_keys_path,
            output_dir=staging_dir,
            cache_dir=None,
            ckpt_state_dict=ckpt_state_dict,
        )
        enc_conv = EncoderConverter(
            ckpt_path=torch_ckpt_path,
            pth_path=torch_pth_path,
            onnx_input_path=encoder_onnx_path,
            output_dir=staging_dir,
            ckpt_state_dict=ckpt_state_dict,
            pth_state_dict=effective_pth_sd,
        )
        t2s_conv.run_full_process()
        enc_conv.run_full_process()

        # 2. Build V4/V5 reference encoder + enc_p + bridge + wns1
        build_ref_enc_and_encp_models(v2_vits_template_path, effective_pth_sd, staging_dir)

        # 3. Build CFM static conditioner + DiT step model
        _, _, dit_meta = build_cfm_dit_models(
            effective_pth_sd,
            staging_dir,
            use_step_embedding=bool(hparams["use_step_embedding"]),
        )

        # 4. Optionally convert a bundled 48kHz HiFi-GAN vocoder directly into character dir
        vocoder_bundled = False
        if vocoder_pth_path:
            voc_arc = stack.enter_context(open_checkpoint(os.fspath(vocoder_pth_path)))
            voc_sd = extract_sovits_state_dict(voc_arc.payload)
            build_hifigan_vocoder_model(voc_sd, staging_dir)
            vocoder_bundled = True

        # 5. Write model_config.json manifest used by ModelManager & Inference at runtime
        manifest = {
            "model_type": model_type,
            "sample_rate": int(hparams["sample_rate"]),
            "vocoder_version": hparams["vocoder_version"],
            "use_step_embedding": bool(hparams["use_step_embedding"]),
            "default_sample_steps": int(hparams["default_sample_steps"]),
            "default_cfg_rate": float(hparams["default_cfg_rate"]),
            "noise_temperature": float(hparams["noise_temperature"]),
            "lora_merged": lora_merged,
            "lora_rank": lora_rank,
            "vocoder_bundled": vocoder_bundled,
            "dit": dit_meta,
        }
        with open(os.path.join(staging_dir, "model_config.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)

        _commit_staged_files(staging_dir, output_dir)
        logger.info(
            "Conversion successful! Saved to: %s (Model Type: %s, LoRA merged: %s)",
            os.path.abspath(output_dir),
            model_type,
            lora_merged,
        )
        return manifest
