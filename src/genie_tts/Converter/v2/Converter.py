from __future__ import annotations

import contextlib
import importlib.resources
import logging
import os
import shutil
import tempfile
from typing import Any, Mapping, Optional, Tuple

from ...Utils.Constants import PACKAGE_NAME
from ..HubDiscovery import find_checkpoints_in_dir
from ..load_state_dict import extract_gpt_state_dict, extract_sovits_state_dict, open_checkpoint
from .EncoderConverter import EncoderConverter
from .T2SConverter import T2SModelConverter
from .VITSConverter import VITSConverter

logger = logging.getLogger(__name__)

# Kept for legacy imports; modern conversion uses in-memory index tables + temp staging dirs.
CACHE_DIR = os.path.join(tempfile.gettempdir(), "genie_tts_converter_cache")
ENCODER_RESOURCE_PATH = "Data/v2/Models/t2s_encoder_fp32.onnx"
STAGE_DECODER_RESOURCE_PATH = "Data/v2/Models/t2s_stage_decoder_fp32.onnx"
FIRST_STAGE_DECODER_RESOURCE_PATH = "Data/v2/Models/t2s_first_stage_decoder_fp32.onnx"
VITS_RESOURCE_PATH = "Data/v2/Models/vits_fp32.onnx"
T2S_KEYS_RESOURCE_PATH = "Data/v2/Keys/t2s_onnx_keys.txt"
VITS_KEYS_RESOURCE_PATH = "Data/v2/Keys/vits_onnx_keys.txt"


def find_ckpt_and_pth(
    directory: str,
    *,
    recursive: bool = True,
    ckpt_filter: Optional[str] = None,
    pth_filter: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Find best matching `(ckpt_path, pth_path)` in `directory` (recursively supports `s1/` & `s2/` layouts)."""
    return find_checkpoints_in_dir(
        directory,
        recursive=recursive,
        ckpt_filter=ckpt_filter,
        pth_filter=pth_filter,
    )


def remove_folder(folder: str) -> None:
    try:
        if os.path.exists(folder):
            shutil.rmtree(folder)
            logger.info("Folder cleaned: %s", folder)
    except Exception as e:
        logger.error("Failed to clean folder %s: %s", folder, e)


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
    ckpt_state_dict: Optional[Mapping[str, Any]] = None,
    pth_state_dict: Optional[Mapping[str, Any]] = None,
) -> None:
    """Convert GPT-SoVITS v2 `.ckpt` + `.pth` into Genie ONNX format using atomic temporary staging."""
    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        logger.warning("The output directory %s is not empty; converted files will overwrite existing targets.", output_dir)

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

        if ckpt_state_dict is None:
            ckpt_arc = stack.enter_context(open_checkpoint(torch_ckpt_path))
            ckpt_state_dict = extract_gpt_state_dict(ckpt_arc.payload)
        if pth_state_dict is None:
            pth_arc = stack.enter_context(open_checkpoint(torch_pth_path))
            pth_state_dict = extract_sovits_state_dict(pth_arc.payload)

        staging_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="genie_v2_stage_"))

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
            adapt_dynamic_shapes=False,
        )
        converter_3 = EncoderConverter(
            ckpt_path=torch_ckpt_path,
            pth_path=torch_pth_path,
            onnx_input_path=encoder_onnx_path,
            output_dir=staging_dir,
            ckpt_state_dict=ckpt_state_dict,
            pth_state_dict=pth_state_dict,
        )

        converter_1.run_full_process()
        converter_2.run_full_process()
        converter_3.run_full_process()
        _commit_staged_files(staging_dir, output_dir)
        logger.info("Conversion successful! Saved to: %s (Model Type: v2)", os.path.abspath(output_dir))
