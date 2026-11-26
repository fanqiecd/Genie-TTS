from __future__ import annotations

import os
from typing import Any, Mapping, Optional

import numpy as np
import onnx

from ..load_state_dict import (
    extract_gpt_state_dict,
    extract_sovits_state_dict,
    open_checkpoint,
    resolve_gpt_tensor,
    resolve_sovits_tensor,
    tensor_shape,
    tensor_to_numpy,
)


class EncoderConverter:
    """Converter creating `t2s_encoder_fp32.bin` (merged GPT + SoVITS FP32 weights) and relinked ONNX."""

    ENCODER_ONNX_KEYS = (
        "encoder.ar_text_embedding.word_embeddings.weight",
        "encoder.bert_proj.weight",
        "encoder.bert_proj.bias",
        "encoder.ar_text_position.alpha",
        "vits.ssl_proj.weight",
        "vits.ssl_proj.bias",
        "vits.quantizer.vq.layers.0._codebook.embed",
    )

    def __init__(
        self,
        ckpt_path: str,
        pth_path: str,
        onnx_input_path: str,
        output_dir: str,
        ckpt_state_dict: Optional[Mapping[str, Any]] = None,
        pth_state_dict: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.ckpt_path: str = ckpt_path
        self.pth_path: str = pth_path
        self.onnx_input_path: str = onnx_input_path
        self.output_dir: str = output_dir
        self._ckpt_state_dict = ckpt_state_dict
        self._pth_state_dict = pth_state_dict

        self.output_bin_path: str = os.path.join(self.output_dir, "t2s_encoder_fp32.bin")
        self.output_onnx_path: str = os.path.join(self.output_dir, "t2s_encoder_fp32.onnx")

        os.makedirs(self.output_dir, exist_ok=True)
        for path in (self.ckpt_path, self.pth_path, self.onnx_input_path):
            if path and not os.path.exists(path):
                raise FileNotFoundError(f"Input file not found! Path: {path}")

    def _export_from_dicts(
        self,
        ckpt_state_dict: Mapping[str, Any],
        pth_state_dict: Mapping[str, Any],
    ) -> None:
        model = onnx.load(self.onnx_input_path, load_external_data=False)
        initializer_map = {init.name: init for init in model.graph.initializer}
        current_offset = 0
        bin_filename = os.path.basename(self.output_bin_path)

        with open(self.output_bin_path, "wb") as f_bin:
            for onnx_key in self.ENCODER_ONNX_KEYS:
                if onnx_key.startswith("encoder."):
                    tensor = resolve_gpt_tensor(ckpt_state_dict, onnx_key)
                elif onnx_key.startswith("vits."):
                    tensor = resolve_sovits_tensor(pth_state_dict, onnx_key)
                else:
                    raise ValueError(f"Unable to determine weight source for ONNX key '{onnx_key}'.")

                if tensor is None:
                    raise ValueError(f"Critical error: Weight for ONNX key '{onnx_key}' not found in checkpoint.")

                actual_shape = tensor_shape(tensor)
                if onnx_key in initializer_map:
                    expected_shape = tuple(int(d) for d in initializer_map[onnx_key].dims)
                    if actual_shape != expected_shape:
                        raise ValueError(
                            f"Shape mismatch for encoder weight '{onnx_key}': "
                            f"checkpoint has {actual_shape}, ONNX template expects {expected_shape}."
                        )

                numpy_array_fp32 = tensor_to_numpy(tensor, dtype=np.float32)
                tensor_bytes = numpy_array_fp32.tobytes()
                tensor_length = len(tensor_bytes)
                f_bin.write(tensor_bytes)

                if onnx_key in initializer_map:
                    tensor_proto = initializer_map[onnx_key]
                    tensor_proto.ClearField("raw_data")
                    tensor_proto.data_location = onnx.TensorProto.EXTERNAL
                    del tensor_proto.external_data[:]
                    for k, v in (
                        ("location", bin_filename),
                        ("offset", str(current_offset)),
                        ("length", str(tensor_length)),
                    ):
                        entry = tensor_proto.external_data.add()
                        entry.key = k
                        entry.value = v

                current_offset += tensor_length

        onnx.save(model, self.output_onnx_path)

    def run_full_process(self) -> None:
        if self._ckpt_state_dict is not None and self._pth_state_dict is not None:
            self._export_from_dicts(self._ckpt_state_dict, self._pth_state_dict)
            return

        with open_checkpoint(self.ckpt_path) as ckpt_arc, open_checkpoint(self.pth_path) as pth_arc:
            ckpt_sd = self._ckpt_state_dict or extract_gpt_state_dict(ckpt_arc.payload)
            pth_sd = self._pth_state_dict or extract_sovits_state_dict(pth_arc.payload)
            self._export_from_dicts(ckpt_sd, pth_sd)
