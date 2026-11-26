from __future__ import annotations

from collections import OrderedDict
import json
import os
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import onnx

from ..load_state_dict import (
    extract_gpt_state_dict,
    open_checkpoint,
    resolve_gpt_tensor,
    tensor_shape,
    tensor_to_numpy,
)


class T2SModelConverter:
    """Converter for GPT (T2S) decoder weights -> `t2s_shared_fp16.bin` + relinked FP32 ONNX decoders."""

    def __init__(
        self,
        torch_ckpt_path: str,
        stage_decoder_onnx_path: str,
        first_stage_decoder_onnx_path: str,
        key_list_file: str,
        output_dir: str,
        cache_dir: Optional[str] = None,
        ckpt_state_dict: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.torch_ckpt_path: str = torch_ckpt_path
        self.stage_decoder_onnx_path: str = stage_decoder_onnx_path
        self.first_stage_decoder_onnx_path: str = first_stage_decoder_onnx_path
        self.key_list_file: str = key_list_file
        self.output_dir: str = output_dir
        self.cache_dir: Optional[str] = cache_dir
        self._ckpt_state_dict = ckpt_state_dict

        os.makedirs(self.output_dir, exist_ok=True)
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

        self.fp16_bin_path: str = os.path.join(self.output_dir, "t2s_shared_fp16.bin")
        self.index_table_path: Optional[str] = (
            os.path.join(self.cache_dir, "t2s_weights_index_fp32.json") if self.cache_dir else None
        )
        self.relinked_encoder_path: str = os.path.join(self.output_dir, "t2s_encoder_fp32.onnx")
        self.relinked_stage_decoder_path: str = os.path.join(self.output_dir, "t2s_stage_decoder_fp32.onnx")
        self.relinked_first_stage_decoder_path: str = os.path.join(
            self.output_dir, "t2s_first_stage_decoder_fp32.onnx"
        )
        self.reconstructed_fp32_bin_path: str = os.path.join(self.output_dir, "t2s_shared_fp32.bin")

        self._index_table: Optional["OrderedDict[str, Dict[str, int]]"] = None
        self._tensor_shapes: Dict[str, Tuple[int, ...]] = {}

    def _write_fp16_bin(self, onnx_keys: list[str], torch_state_dict: Mapping[str, Any]) -> None:
        index_table: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
        current_fp32_offset = 0

        with open(self.fp16_bin_path, "wb") as f_bin:
            for onnx_key in onnx_keys:
                torch_tensor = resolve_gpt_tensor(torch_state_dict, onnx_key)
                if torch_tensor is None:
                    raise ValueError(
                        f"Critical error: GPT weight key for '{onnx_key}' not found in '{self.torch_ckpt_path}'."
                    )
                self._tensor_shapes[onnx_key] = tensor_shape(torch_tensor)
                numpy_array_fp16 = tensor_to_numpy(torch_tensor, dtype=np.float16)
                raw_bytes = numpy_array_fp16.tobytes()
                f_bin.write(raw_bytes)
                tensor_length_fp32 = len(raw_bytes) * 2
                index_table[onnx_key] = {"offset": current_fp32_offset, "length": tensor_length_fp32}
                current_fp32_offset += tensor_length_fp32

        self._index_table = index_table
        if self.index_table_path:
            with open(self.index_table_path, "w", encoding="utf-8") as f_json:
                json.dump(index_table, f_json, indent=4)

    def step1_create_fp16_bin_with_key_mapping(self) -> None:
        if not os.path.exists(self.key_list_file):
            raise FileNotFoundError(
                f"Stage 1 requires the key list file, but it was not found: {self.key_list_file}"
            )

        with open(self.key_list_file, "r", encoding="utf-8") as f:
            onnx_keys = [line.strip() for line in f if line.strip()]

        if self._ckpt_state_dict is not None:
            self._write_fp16_bin(onnx_keys, self._ckpt_state_dict)
        else:
            with open_checkpoint(self.torch_ckpt_path) as arc:
                gpt_sd = extract_gpt_state_dict(arc.payload)
                self._write_fp16_bin(onnx_keys, gpt_sd)

    def step2_relink_onnx_for_fp32(self, old_model: str, new_model: str) -> None:
        index_table = self._index_table
        if index_table is None:
            if not self.index_table_path or not os.path.exists(self.index_table_path):
                raise FileNotFoundError(
                    f"Stage 2 requires an index table; run step1 first or provide '{self.index_table_path}'."
                )
            with open(self.index_table_path, "r", encoding="utf-8") as f:
                index_table = json.load(f)

        model = onnx.load_model(old_model, load_external_data=False)
        reconstructed_bin_filename = os.path.basename(self.reconstructed_fp32_bin_path)

        for tensor in model.graph.initializer:
            if tensor.name in index_table:
                actual_shape = self._tensor_shapes.get(tensor.name)
                expected_shape = tuple(int(d) for d in tensor.dims)
                if actual_shape is not None and actual_shape != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for T2S weight '{tensor.name}': "
                        f"checkpoint has {actual_shape}, ONNX template expects {expected_shape}."
                    )
                tensor.ClearField("raw_data")
                tensor.data_location = onnx.TensorProto.EXTERNAL
                info = index_table[tensor.name]
                del tensor.external_data[:]
                for k, v in (
                    ("location", reconstructed_bin_filename),
                    ("offset", str(info["offset"])),
                    ("length", str(info["length"])),
                ):
                    entry = tensor.external_data.add()
                    entry.key = k
                    entry.value = v

        onnx.save(model, new_model)

    @staticmethod
    def step3_reconstruct_fp32_bin_from_fp16(fp16_bin_path: str, output_fp32_bin_path: str) -> None:
        fp16_array = np.fromfile(fp16_bin_path, dtype=np.float16)
        fp32_array = fp16_array.astype(np.float32)
        fp32_array.tofile(output_fp32_bin_path)

    def run_full_process(self) -> None:
        self.step1_create_fp16_bin_with_key_mapping()
        self.step2_relink_onnx_for_fp32(self.stage_decoder_onnx_path, self.relinked_stage_decoder_path)
        self.step2_relink_onnx_for_fp32(self.first_stage_decoder_onnx_path, self.relinked_first_stage_decoder_path)
