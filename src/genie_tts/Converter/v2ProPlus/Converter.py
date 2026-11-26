from __future__ import annotations

import contextlib
import importlib.resources
import logging
import os
import shutil
import tempfile
from typing import Any, Mapping, Optional

from ...Utils.Constants import PACKAGE_NAME
from ..load_state_dict import extract_gpt_state_dict, extract_sovits_state_dict, open_checkpoint
from ..v2.Converter import (
    ENCODER_RESOURCE_PATH,
    FIRST_STAGE_DECODER_RESOURCE_PATH,
    STAGE_DECODER_RESOURCE_PATH,
    T2S_KEYS_RESOURCE_PATH,
)
from ..v2.EncoderConverter import EncoderConverter
from ..v2.T2SConverter import T2SModelConverter
from ..v2.VITSConverter import VITSConverter
from .PromptEncoderConverter import PromptEncoderConverter

logger = logging.getLogger(__name__)

VITS_RESOURCE_PATH = "Data/v2ProPlus/Models/vits_fp32.onnx"
PROMPT_ENCODER_RESOURCE_PATH = "Data/v2ProPlus/Models/prompt_encoder_fp32.onnx"
VITS_KEYS_RESOURCE_PATH = "Data/v2ProPlus/Keys/vits_weights.txt"
PROMPT_ENCODER_KEYS_RESOURCE_PATH = "Data/v2ProPlus/Keys/prompt_encoder_weights.txt"


def _commit_staged_files(staging_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(staging_dir):
        src = os.path.join(staging_dir, fname)
        dst = os.path.join(output_dir, fname)
        if os.path.isfile(src):
            shutil.move(src, dst)


def convert(
    torch_ckpt_path: str,
    torch_pth_path: str,
    output_dir: str,
    *,
    model_type: str = "v2ProPlus",
    ckpt_state_dict: Optional[Mapping[str, Any]] = None,
    pth_state_dict: Optional[Mapping[str, Any]] = None,
) -> None:
    """Convert GPT-SoVITS v2Pro or v2ProPlus `.ckpt` + `.pth` into Genie ONNX format using atomic staging."""
    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        logger.warning("The output directory %s is not empty; converted files will overwrite existing targets.", output_dir)

    adapt_v2pro = model_type.lower() == "v2pro"

    with contextlib.ExitStack() as stack:
        files = importlib.resources.files(PACKAGE_NAME)

        def enter(p: str) -> str:
            return str(stack.enter_context(importlib.resources.as_file(files.joinpath(p))))

        encoder_onnx_path = enter(ENCODER_RESOURCE_PATH)
        stage_decoder_path = enter(STAGE_DECODER_RESOURCE_PATH)
        first_stage_decoder_path = enter(FIRST_STAGE_DECODER_RESOURCE_PATH)
        vits_onnx_path = enter(VITS_RESOURCE_PATH)
        t2s_keys_path = enter(T2S_KEYS_RESOURCE_PATH)
        vits_keys_path = enter(VITS_KEYS_RESOURCE_PATH)
        prompt_encoder_path = enter(PROMPT_ENCODER_RESOURCE_PATH)
        prompt_encoder_keys_path = enter(PROMPT_ENCODER_KEYS_RESOURCE_PATH)

        if ckpt_state_dict is None:
            ckpt_arc = stack.enter_context(open_checkpoint(torch_ckpt_path))
            ckpt_state_dict = extract_gpt_state_dict(ckpt_arc.payload)
        if pth_state_dict is None:
            pth_arc = stack.enter_context(open_checkpoint(torch_pth_path))
            pth_state_dict = extract_sovits_state_dict(pth_arc.payload)

        staging_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix=f"genie_{model_type.lower()}_stage_"))

        converter_1 = T2SModelConverter(
            torch_ckpt_path=torch_ckpt_path,
            stage_decoder_onnx_path=stage_decoder_path,
            first_stage_decoder_onnx_path=first_stage_decoder_path,
            key_list_file=t2s_keys_path,
            output_dir=staging_dir,
            cache_dir=None,
            ckpt_state_dict=ckpt_state_dict,
        )
        converter_2 = VITSConverter(
            torch_pth_path=torch_pth_path,
            vits_onnx_path=vits_onnx_path,
            key_list_file=vits_keys_path,
            output_dir=staging_dir,
            cache_dir=None,
            pth_state_dict=pth_state_dict,
            adapt_dynamic_shapes=adapt_v2pro,
        )
        converter_3 = EncoderConverter(
            ckpt_path=torch_ckpt_path,
            pth_path=torch_pth_path,
            onnx_input_path=encoder_onnx_path,
            output_dir=staging_dir,
            ckpt_state_dict=ckpt_state_dict,
            pth_state_dict=pth_state_dict,
        )
        converter_4 = PromptEncoderConverter(
            torch_pth_path=torch_pth_path,
            prompt_encoder_onnx_path=prompt_encoder_path,
            key_list_file=prompt_encoder_keys_path,
            output_dir=staging_dir,
            cache_dir=None,
            pth_state_dict=pth_state_dict,
        )

        converter_1.run_full_process()
        converter_2.run_full_process()
        converter_3.run_full_process()
        converter_4.run_full_process()
        _commit_staged_files(staging_dir, output_dir)
        logger.info("Conversion successful! Saved to: %s (Model Type: %s)", os.path.abspath(output_dir), model_type)
