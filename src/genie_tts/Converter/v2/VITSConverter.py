from __future__ import annotations

from collections import OrderedDict
import json
import os
import re
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import onnx

from ..load_state_dict import (
    extract_sovits_state_dict,
    open_checkpoint,
    resolve_sovits_tensor,
    tensor_shape,
    tensor_to_numpy,
)

_UPS_NODE_RE = re.compile(r"ups\.(\d+)")


class VITSConverter:
    """Converter creating `vits_fp16.bin` and relinked `vits_fp32.onnx` (supports v2, v2Pro, and v2ProPlus)."""

    def __init__(
        self,
        torch_pth_path: str,
        vits_onnx_path: str,
        key_list_file: str,
        output_dir: str,
        cache_dir: Optional[str] = None,
        pth_state_dict: Optional[Mapping[str, Any]] = None,
        adapt_dynamic_shapes: bool = False,
    ) -> None:
        self.torch_pth_path: str = torch_pth_path
        self.vits_onnx_path: str = vits_onnx_path
        self.key_list_file: str = key_list_file
        self.output_dir: str = output_dir
        self.cache_dir: Optional[str] = cache_dir
        self._pth_state_dict = pth_state_dict
        self.adapt_dynamic_shapes: bool = adapt_dynamic_shapes

        self.fp16_bin_path: str = os.path.join(self.output_dir, "vits_fp16.bin")
        self.index_table_path: Optional[str] = (
            os.path.join(self.cache_dir, "vits_weights_index_fp32.json") if self.cache_dir else None
        )
        self.relinked_fp32_onnx_path: str = os.path.join(self.output_dir, "vits_fp32.onnx")
        self.reconstructed_fp32_bin_path: str = os.path.join(self.output_dir, "vits_fp32.bin")

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        if not os.path.exists(self.key_list_file):
            raise FileNotFoundError(f"Key list file not found! Path: {self.key_list_file}")

        self._index_table: Optional["OrderedDict[str, Dict[str, int]]"] = None
        self._tensor_shapes: Dict[str, Tuple[int, ...]] = {}

    def _write_fp16_bin(self, onnx_keys: list[str], torch_state_dict: Mapping[str, Any]) -> None:
        index_table: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
        current_fp32_offset = 0

        with open(self.fp16_bin_path, "wb") as f_bin:
            for onnx_key in onnx_keys:
                torch_tensor = resolve_sovits_tensor(torch_state_dict, onnx_key)
                if torch_tensor is None:
                    raise ValueError(
                        f"Critical error: SoVITS weight key for '{onnx_key}' not found in '{self.torch_pth_path}'."
                    )
                self._tensor_shapes[onnx_key] = tensor_shape(torch_tensor)
                numpy_array_fp16 = tensor_to_numpy(torch_tensor, dtype=np.float16)
                tensor_bytes_fp16 = numpy_array_fp16.tobytes()
                f_bin.write(tensor_bytes_fp16)
                tensor_length_fp32 = len(tensor_bytes_fp16) * 2
                index_table[onnx_key] = {
                    "offset": current_fp32_offset,
                    "length": tensor_length_fp32,
                }
                current_fp32_offset += tensor_length_fp32

        self._index_table = index_table
        if self.index_table_path:
            with open(self.index_table_path, "w", encoding="utf-8") as f_json:
                json.dump(index_table, f_json, indent=4)

    def step1_create_fp16_bin_and_fp32_index(self) -> None:
        with open(self.key_list_file, "r", encoding="utf-8") as f:
            onnx_keys = [line.strip() for line in f if line.strip()]

        if self._pth_state_dict is not None:
            self._write_fp16_bin(onnx_keys, self._pth_state_dict)
        else:
            with open_checkpoint(self.torch_pth_path) as arc:
                pth_sd = extract_sovits_state_dict(arc.payload)
                self._write_fp16_bin(onnx_keys, pth_sd)

    def _adapt_conv_transpose_nodes(self, model: onnx.ModelProto) -> None:
        """Update `dec.ups.<i>/ConvTranspose` kernel_shape and pads for v2Pro (e.g. k=16, pad=3 vs v2ProPlus k=20, pad=5)."""
        for node in model.graph.node:
            if node.op_type != "ConvTranspose":
                continue
            m = _UPS_NODE_RE.search(node.name)
            if not m:
                continue
            ups_idx = m.group(1)
            weight_shape = self._tensor_shapes.get(f"vq_model.dec.ups.{ups_idx}.weight_v")
            if not weight_shape or len(weight_shape) < 3:
                continue
            kernel_size = int(weight_shape[2])
            stride = 1
            for attr in node.attribute:
                if attr.name == "strides" and attr.ints:
                    stride = int(attr.ints[0])
                    break
            pad = max(0, (kernel_size - stride) // 2)
            for attr in node.attribute:
                if attr.name == "kernel_shape":
                    del attr.ints[:]
                    attr.ints.append(kernel_size)
                elif attr.name == "pads":
                    del attr.ints[:]
                    attr.ints.extend([pad, pad])

    def step2_relink_onnx_for_fp32(self) -> None:
        index_table = self._index_table
        if index_table is None:
            if not self.index_table_path or not os.path.exists(self.index_table_path):
                raise FileNotFoundError(
                    f"Stage 2 requires an index table; run step1 first or provide '{self.index_table_path}'."
                )
            with open(self.index_table_path, "r", encoding="utf-8") as f:
                index_table = json.load(f)

        model = onnx.load_model(self.vits_onnx_path, load_external_data=False)
        reconstructed_bin_filename = os.path.basename(self.reconstructed_fp32_bin_path)

        for tensor in model.graph.initializer:
            if tensor.name in index_table:
                actual_shape = self._tensor_shapes.get(tensor.name)
                expected_shape = tuple(int(d) for d in tensor.dims)
                if actual_shape is not None and actual_shape != expected_shape:
                    if self.adapt_dynamic_shapes and len(actual_shape) == len(expected_shape):
                        del tensor.dims[:]
                        tensor.dims.extend(actual_shape)
                    else:
                        raise ValueError(
                            f"Shape mismatch for VITS weight '{tensor.name}': "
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

        if self.adapt_dynamic_shapes:
            self._adapt_conv_transpose_nodes(model)

        onnx.save(model, self.relinked_fp32_onnx_path)

    @staticmethod
    def step3_reconstruct_fp32_bin_from_fp16(fp16_bin_path: str, output_fp32_bin_path: str) -> None:
        fp16_array = np.fromfile(fp16_bin_path, dtype=np.float16)
        fp32_array = fp16_array.astype(np.float32)
        fp32_array.tofile(output_fp32_bin_path)

    def run_full_process(self) -> None:
        self.step1_create_fp16_bin_and_fp32_index()
        self.step2_relink_onnx_for_fp32()
