"""Programmatic, zero-PyTorch ONNX graph builders for GPT-SoVITS V4 & V5 (v5dev / v5turbo).

Constructs exact, opset-17 ONNX models with FP16 external `.bin` weight files directly from
PyTorch state dicts (loaded lazily via `load_state_dict.py`):
1. `v4_ref_enc_fp32.onnx` + `v4_ref_enc_fp16.bin`: pruned reference audio MelStyleEncoder (`ref_audio -> ge`).
2. `v4_encp_fp32.onnx` + `v4_encp_fp16.bin`: pruned V2 `quantizer + enc_p` + appended `bridge + Resize(2x) + wns1` WaveNet.
3. `cfm_cond_fp32.onnx` + `cfm_cond_fp16.bin`: invariant `TextEmbedding` (freqs_cis + 4x ConvNeXtV2) + static input projections.
4. `cfm_dit_fp32.onnx` + `cfm_dit_fp16.bin`: 22-layer `DiT` step model with fused `com.microsoft.MultiHeadAttention`,
   exact 64-dim partial RoPE matching upstream `x_transformers`, `AdaLayerNormZero`, and optional `d_embed` (V4).
5. `vocoder_fp32.onnx` + `vocoder_fp16.bin`: exact 48kHz HiFi-GAN Generator shared across V4 and V5.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from ...Audio.MelProcessing import precompute_text_freqs_cis
from ..load_state_dict import resolve_sovits_tensor, tensor_to_numpy

logger = logging.getLogger(__name__)

_REF_ENC_GE_TENSOR = "/vq_model/ref_enc/Unsqueeze_6_output_0"
_ENCP_OUT_TENSOR = "/vq_model/enc_p/encoder2/Mul_1_output_0"
_EXTERNAL_MIN_ELEMS = 64


# ---------------------------------------------------------------------------
# Weight lookup & weight_norm folding helpers
# ---------------------------------------------------------------------------

def _get_tensor(sd: Mapping[str, Any], key: str, dtype: Any = np.float32) -> np.ndarray:
    val = resolve_sovits_tensor(sd, key)
    if val is None:
        raise KeyError(f"Required weight tensor '{key}' was not found in SoVITS checkpoint.")
    return tensor_to_numpy(val, dtype=dtype)


def _get_optional_tensor(sd: Mapping[str, Any], key: str, dtype: Any = np.float32) -> Optional[np.ndarray]:
    val = resolve_sovits_tensor(sd, key)
    if val is None:
        return None
    return tensor_to_numpy(val, dtype=dtype)


def _get_folded_weight(sd: Mapping[str, Any], prefix: str) -> np.ndarray:
    """Resolve `{prefix}.weight` or losslessly fold PyTorch weight_norm (`weight_g` & `weight_v`)."""
    direct = _get_optional_tensor(sd, f"{prefix}.weight", dtype=np.float32)
    if direct is not None:
        return direct
    wv = _get_optional_tensor(sd, f"{prefix}.weight_v", dtype=np.float32)
    wg = _get_optional_tensor(sd, f"{prefix}.weight_g", dtype=np.float32)
    if wv is None or wg is None:
        raise KeyError(f"Missing weight or weight_norm pair for '{prefix}'.")
    axes = tuple(idx for idx, dim in enumerate(wg.shape) if dim == 1)
    if not axes:
        axes = tuple(range(1, wv.ndim))
    norm = np.sqrt(np.sum(wv * wv, axis=axes, keepdims=True) + 1e-12)
    return np.ascontiguousarray((wv / norm) * wg, dtype=np.float32)


class _ExternalFP16Builder:
    """Utility constructing opset-17 ONNX graphs while streaming float weights to an FP16 `.bin`."""

    def __init__(self, bin_filename: str, bin_path: str) -> None:
        self.bin_filename = bin_filename
        self.bin_path = bin_path
        self.nodes: List[onnx.NodeProto] = []
        self.initializers: List[onnx.TensorProto] = []
        self._init_names: set[str] = set()
        self._fp16_chunks: List[np.ndarray] = []
        self._fp32_byte_offset: int = 0
        self._name_counter: int = 0
        self._uses_ms_domain: bool = False

    def next_name(self, prefix: str = "t") -> str:
        self._name_counter += 1
        return f"/{prefix}_{self._name_counter}"

    def add_float_weight(self, name: str, arr: np.ndarray, *, force_inline: bool = False) -> str:
        if name in self._init_names:
            return name
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        self._init_names.add(name)
        if force_inline or arr_f32.size <= _EXTERNAL_MIN_ELEMS:
            self.initializers.append(numpy_helper.from_array(arr_f32, name=name))
            return name

        fp16_flat = np.ascontiguousarray(arr_f32.astype(np.float16).ravel())
        fp32_len = int(fp16_flat.size) * 4
        tensor = onnx.TensorProto()
        tensor.name = name
        tensor.data_type = TensorProto.FLOAT
        tensor.dims.extend(int(d) for d in arr_f32.shape)
        tensor.data_location = TensorProto.EXTERNAL
        for k, v in (
            ("location", self.bin_filename),
            ("offset", str(self._fp32_byte_offset)),
            ("length", str(fp32_len)),
        ):
            e = tensor.external_data.add()
            e.key = k
            e.value = v
        self.initializers.append(tensor)
        self._fp16_chunks.append(fp16_flat)
        self._fp32_byte_offset += fp32_len
        return name

    def add_const(self, name: str, arr: np.ndarray) -> str:
        if name in self._init_names:
            return name
        self._init_names.add(name)
        self.initializers.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
        return name

    def node(self, op_type: str, inputs: Sequence[str], outputs: Sequence[str], *, domain: str = "", **attrs: Any) -> List[str]:
        if domain == "com.microsoft":
            self._uses_ms_domain = True
        self.nodes.append(helper.make_node(op_type, list(inputs), list(outputs), domain=domain, **attrs))
        return list(outputs)

    def linear(
        self,
        x: str,
        weight_nk: np.ndarray,
        bias: Optional[np.ndarray],
        name_prefix: str,
    ) -> str:
        """Emit `MatMul(x, W^T) [+ Add(..., bias)]` with pre-transposed 2D constant weight `[K, N]`."""
        w_kn = np.ascontiguousarray(weight_nk.T, dtype=np.float32)
        w_name = self.add_float_weight(f"{name_prefix}.weight_kn", w_kn)
        mm_out = self.next_name(f"{name_prefix}_mm")
        self.node("MatMul", [x, w_name], [mm_out])
        if bias is not None:
            b_name = self.add_float_weight(f"{name_prefix}.bias", bias)
            add_out = self.next_name(f"{name_prefix}_add")
            self.node("Add", [mm_out, b_name], [add_out])
            return add_out
        return mm_out

    def silu(self, x: str, prefix: str = "silu") -> str:
        sig = self.next_name(f"{prefix}_sig")
        out = self.next_name(f"{prefix}_out")
        self.node("Sigmoid", [x], [sig])
        self.node("Mul", [x, sig], [out])
        return out

    def mish(self, x: str, prefix: str = "mish") -> str:
        sp = self.next_name(f"{prefix}_sp")
        th = self.next_name(f"{prefix}_th")
        out = self.next_name(f"{prefix}_out")
        self.node("Softplus", [x], [sp])
        self.node("Tanh", [sp], [th])
        self.node("Mul", [x, th], [out])
        return out

    def gelu_exact(self, x: str, prefix: str = "gelu") -> str:
        """Exact erf GELU: 0.5 * x * (1 + erf(x / sqrt(2)))."""
        c_inv_sqrt2 = self.add_const("_c_inv_sqrt2", np.array(1.0 / math.sqrt(2.0), dtype=np.float32))
        c_one = self.add_const("_c_one", np.array(1.0, dtype=np.float32))
        c_half = self.add_const("_c_half", np.array(0.5, dtype=np.float32))
        s = self.next_name(f"{prefix}_s")
        e = self.next_name(f"{prefix}_erf")
        p = self.next_name(f"{prefix}_p1")
        h = self.next_name(f"{prefix}_hx")
        out = self.next_name(f"{prefix}_out")
        self.node("Mul", [x, c_inv_sqrt2], [s])
        self.node("Erf", [s], [e])
        self.node("Add", [e, c_one], [p])
        self.node("Mul", [x, c_half], [h])
        self.node("Mul", [h, p], [out])
        return out

    def gelu_tanh(self, x: str, prefix: str = "gelu_t") -> str:
        """Tanh-approximated GELU matching PyTorch `nn.GELU(approximate='tanh')`."""
        c_half = self.add_const("_c_half", np.array(0.5, dtype=np.float32))
        c_one = self.add_const("_c_one", np.array(1.0, dtype=np.float32))
        c_k = self.add_const("_c_gelu_k", np.array(math.sqrt(2.0 / math.pi), dtype=np.float32))
        c_coef = self.add_const("_c_gelu_coef", np.array(0.044715, dtype=np.float32))
        x2 = self.next_name(f"{prefix}_x2")
        x3 = self.next_name(f"{prefix}_x3")
        cx3 = self.next_name(f"{prefix}_cx3")
        inner = self.next_name(f"{prefix}_in")
        scaled = self.next_name(f"{prefix}_sc")
        th = self.next_name(f"{prefix}_th")
        p1 = self.next_name(f"{prefix}_p1")
        hx = self.next_name(f"{prefix}_hx")
        out = self.next_name(f"{prefix}_out")
        self.node("Mul", [x, x], [x2])
        self.node("Mul", [x2, x], [x3])
        self.node("Mul", [x3, c_coef], [cx3])
        self.node("Add", [x, cx3], [inner])
        self.node("Mul", [inner, c_k], [scaled])
        self.node("Tanh", [scaled], [th])
        self.node("Add", [th, c_one], [p1])
        self.node("Mul", [x, c_half], [hx])
        self.node("Mul", [hx, p1], [out])
        return out

    def save(
        self,
        onnx_path: str,
        graph_name: str,
        inputs: Sequence[onnx.ValueInfoProto],
        outputs: Sequence[onnx.ValueInfoProto],
    ) -> None:
        graph = helper.make_graph(
            nodes=self.nodes,
            name=graph_name,
            inputs=list(inputs),
            outputs=list(outputs),
            initializer=self.initializers,
        )
        opsets = [helper.make_opsetid("", 17)]
        if self._uses_ms_domain:
            opsets.append(helper.make_opsetid("com.microsoft", 1))
        model = helper.make_model(graph, opset_imports=opsets, ir_version=9)
        onnx.save(model, onnx_path)
        with open(self.bin_path, "wb") as fh:
            for chunk in self._fp16_chunks:
                fh.write(chunk.tobytes())


# ---------------------------------------------------------------------------
# 1 & 2. Pruned ref_enc and enc_p + bridge + Resize(2x) + wns1 WaveNet
# ---------------------------------------------------------------------------

def _backward_reachable_subgraph(
    nodes: Sequence[onnx.NodeProto],
    target_outputs: Sequence[str],
    stop_tensors: set[str],
) -> Tuple[List[onnx.NodeProto], set[str]]:
    prod_map: Dict[str, onnx.NodeProto] = {}
    for n in nodes:
        for out in n.output:
            if out:
                prod_map[out] = n

    needed_nodes: set[int] = set()
    needed_tensors: set[str] = set()
    stack = list(target_outputs)
    while stack:
        t = stack.pop()
        if not t or t in needed_tensors:
            continue
        needed_tensors.add(t)
        if t in stop_tensors:
            continue
        prod = prod_map.get(t)
        if prod is not None and id(prod) not in needed_nodes:
            needed_nodes.add(id(prod))
            for inp in prod.input:
                if inp and inp not in needed_tensors:
                    stack.append(inp)

    ordered = [n for n in nodes if id(n) in needed_nodes]
    return ordered, needed_tensors


def _write_pruned_model_with_weights(
    template_proto: onnx.ModelProto,
    kept_nodes: List[onnx.NodeProto],
    kept_tensors: set[str],
    pth_sd: Mapping[str, Any],
    *,
    inputs: List[onnx.ValueInfoProto],
    outputs: List[onnx.ValueInfoProto],
    onnx_path: str,
    bin_filename: str,
    bin_path: str,
    extra_nodes: Optional[List[onnx.NodeProto]] = None,
    extra_inits: Optional[List[onnx.TensorProto]] = None,
    extra_fp16_chunks: Optional[List[np.ndarray]] = None,
    extra_fp32_byte_offset: int = 0,
    graph_name: str = "genie_v4",
) -> None:
    """Copy inline initializers and bind all external initializers to `pth_sd` packed into `bin_path`."""
    inits: List[onnx.TensorProto] = []
    fp16_chunks: List[np.ndarray] = list(extra_fp16_chunks or [])
    fp32_offset = int(extra_fp32_byte_offset)

    # First include any extra inline/external initializers already constructed for appended tail
    if extra_inits:
        inits.extend(extra_inits)

    existing_names = {t.name for t in inits}
    for orig_init in template_proto.graph.initializer:
        if orig_init.name not in kept_tensors or orig_init.name in existing_names:
            continue
        existing_names.add(orig_init.name)
        if orig_init.data_location == TensorProto.EXTERNAL:
            arr = _get_tensor(pth_sd, orig_init.name, dtype=np.float32)
            fp16_flat = np.ascontiguousarray(arr.astype(np.float16).ravel())
            fp32_len = int(fp16_flat.size) * 4
            t = onnx.TensorProto()
            t.name = orig_init.name
            t.data_type = TensorProto.FLOAT
            t.dims.extend(int(d) for d in arr.shape)
            t.data_location = TensorProto.EXTERNAL
            for k, v in (
                ("location", bin_filename),
                ("offset", str(fp32_offset)),
                ("length", str(fp32_len)),
            ):
                e = t.external_data.add()
                e.key = k
                e.value = v
            inits.append(t)
            fp16_chunks.append(fp16_flat)
            fp32_offset += fp32_len
        else:
            # Inline constant (e.g. STFT Hann window, shapes, axes)
            t_copy = onnx.TensorProto()
            t_copy.CopyFrom(orig_init)
            inits.append(t_copy)

    all_nodes: List[onnx.NodeProto] = []
    for n in kept_nodes:
        nc = onnx.NodeProto()
        nc.CopyFrom(n)
        all_nodes.append(nc)
    if extra_nodes:
        all_nodes.extend(extra_nodes)

    graph = helper.make_graph(
        nodes=all_nodes,
        name=graph_name,
        inputs=inputs,
        outputs=outputs,
        initializer=inits,
    )
    opsets = [onnx.OperatorSetIdProto(domain=op.domain, version=op.version) for op in template_proto.opset_import]
    ir_ver = min(int(template_proto.ir_version or 9), 10)
    model = helper.make_model(graph, opset_imports=opsets, ir_version=ir_ver)
    onnx.save(model, onnx_path)
    with open(bin_path, "wb") as fh:
        for chunk in fp16_chunks:
            fh.write(chunk.tobytes())


def build_ref_enc_and_encp_models(
    v2_vits_template_path: str,
    pth_sd: Mapping[str, Any],
    output_dir: str,
) -> Tuple[str, str]:
    """Build `v4_ref_enc_fp32.onnx` and `v4_encp_fp32.onnx` (with appended `bridge + Resize(2x) + wns1`)."""
    os.makedirs(output_dir, exist_ok=True)
    tmpl = onnx.load(v2_vits_template_path, load_external_data=False)
    tmpl_inputs = {i.name: i for i in tmpl.graph.input}

    # --- Model 1: v4_ref_enc_fp32.onnx (ref_audio [1, N_32k] -> ge [1, 512, 1]) ---
    ref_nodes, ref_tensors = _backward_reachable_subgraph(
        tmpl.graph.node,
        target_outputs=[_REF_ENC_GE_TENSOR],
        stop_tensors={"ref_audio"},
    )
    ref_nodes_renamed: List[onnx.NodeProto] = []
    for n in ref_nodes:
        nc = onnx.NodeProto()
        nc.CopyFrom(n)
        for idx, out in enumerate(nc.output):
            if out == _REF_ENC_GE_TENSOR:
                nc.output[idx] = "ge"
        ref_nodes_renamed.append(nc)

    ref_onnx_path = os.path.join(output_dir, "v4_ref_enc_fp32.onnx")
    ref_bin_name = "v4_ref_enc_fp16.bin"
    ref_bin_path = os.path.join(output_dir, ref_bin_name)
    _write_pruned_model_with_weights(
        tmpl,
        ref_nodes_renamed,
        ref_tensors,
        pth_sd,
        inputs=[tmpl_inputs["ref_audio"]],
        outputs=[helper.make_tensor_value_info("ge", TensorProto.FLOAT, [1, 512, 1])],
        onnx_path=ref_onnx_path,
        bin_filename=ref_bin_name,
        bin_path=ref_bin_path,
        graph_name="v4_ref_enc",
    )

    # --- Model 2: v4_encp_fp32.onnx ((text_seq, pred_semantic, ge) -> fea [1, 512, 4*T_sem]) ---
    encp_nodes, encp_tensors = _backward_reachable_subgraph(
        tmpl.graph.node,
        target_outputs=[_ENCP_OUT_TENSOR],
        stop_tensors={"text_seq", "pred_semantic", _REF_ENC_GE_TENSOR},
    )
    encp_nodes_clean: List[onnx.NodeProto] = []
    for n in encp_nodes:
        nc = onnx.NodeProto()
        nc.CopyFrom(n)
        for idx, inp in enumerate(nc.input):
            if inp == _REF_ENC_GE_TENSOR:
                nc.input[idx] = "ge"
        encp_nodes_clean.append(nc)

    # Build the V4/V5 tail (`bridge -> Resize(2x) -> wns1`) with pre-folded weight_norm
    encp_bin_name = "v4_encp_fp16.bin"
    encp_bin_path = os.path.join(output_dir, encp_bin_name)
    tail = _ExternalFP16Builder(encp_bin_name, encp_bin_path)

    # 1) bridge: Conv1d(192 -> 512, k=1) + LeakyReLU(0.01)
    bw = tail.add_float_weight("bridge.0.weight", _get_tensor(pth_sd, "bridge.0.weight"))
    bb = tail.add_float_weight("bridge.0.bias", _get_tensor(pth_sd, "bridge.0.bias"))
    b0 = tail.next_name("bridge_conv")
    b1 = tail.next_name("bridge_lrelu")
    tail.node("Conv", [_ENCP_OUT_TENSOR, bw, bb], [b0])
    tail.node("LeakyRelu", [b0], [b1], alpha=0.01)

    # 2) F.interpolate(scale_factor=2, mode="nearest") -> [1, 512, 4*T_sem]
    scales_2x = tail.add_const("v4_resize_scales_2x", np.array([1.0, 1.0, 2.0], dtype=np.float32))
    fea_up = tail.next_name("bridge_up2x")
    tail.node(
        "Resize",
        [b1, "", scales_2x],
        [fea_up],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    )

    # 3) wns1 = Encoder(512, 512, 512, kernel_size=5, dilation_rate=1, n_layers=8, gin_channels=512)
    w_pre_w = tail.add_float_weight("wns1.pre.weight", _get_tensor(pth_sd, "wns1.pre.weight"))
    w_pre_b = tail.add_float_weight("wns1.pre.bias", _get_tensor(pth_sd, "wns1.pre.bias"))
    x = tail.next_name("wns1_pre")
    tail.node("Conv", [fea_up, w_pre_w, w_pre_b], [x])

    cond_w = tail.add_float_weight("wns1.enc.cond_layer.weight", _get_folded_weight(pth_sd, "wns1.enc.cond_layer"))
    cond_b = tail.add_float_weight("wns1.enc.cond_layer.bias", _get_tensor(pth_sd, "wns1.enc.cond_layer.bias"))
    cond_all = tail.next_name("wns1_cond")
    tail.node("Conv", ["ge", cond_w, cond_b], [cond_all])

    hidden_ch = int(_get_tensor(pth_sd, "wns1.pre.bias").shape[0])
    n_layers = 0
    while _get_optional_tensor(pth_sd, f"wns1.enc.in_layers.{n_layers}.bias") is not None:
        n_layers += 1
    if n_layers == 0:
        raise KeyError("Could not find wns1.enc.in_layers.* weights in V4/V5 checkpoint.")

    split_2h = tail.add_const("wns1_split_2h", np.array([hidden_ch, hidden_ch], dtype=np.int64))
    axis_1 = tail.add_const("wns1_axis_1", np.array([1], dtype=np.int64))
    wn_output: Optional[str] = None

    for i in range(n_layers):
        in_w = tail.add_float_weight(
            f"wns1.enc.in_layers.{i}.weight",
            _get_folded_weight(pth_sd, f"wns1.enc.in_layers.{i}"),
        )
        in_b = tail.add_float_weight(
            f"wns1.enc.in_layers.{i}.bias",
            _get_tensor(pth_sd, f"wns1.enc.in_layers.{i}.bias"),
        )
        k_size = int(_get_folded_weight(pth_sd, f"wns1.enc.in_layers.{i}").shape[2])
        pad = (k_size - 1) // 2
        x_in = tail.next_name(f"wns1_l{i}_in")
        tail.node("Conv", [x, in_w, in_b], [x_in], pads=[pad, pad])

        st = tail.add_const(f"wns1_l{i}_st", np.array([i * 2 * hidden_ch], dtype=np.int64))
        en = tail.add_const(f"wns1_l{i}_en", np.array([(i + 1) * 2 * hidden_ch], dtype=np.int64))
        g_l = tail.next_name(f"wns1_l{i}_gl")
        tail.node("Slice", [cond_all, st, en, axis_1], [g_l])

        in_act = tail.next_name(f"wns1_l{i}_act_in")
        tail.node("Add", [x_in, g_l], [in_act])
        t_part, s_part = tail.next_name(f"wns1_l{i}_t"), tail.next_name(f"wns1_l{i}_s")
        tail.node("Split", [in_act, split_2h], [t_part, s_part], axis=1)
        th, sg = tail.next_name(f"wns1_l{i}_th"), tail.next_name(f"wns1_l{i}_sg")
        tail.node("Tanh", [t_part], [th])
        tail.node("Sigmoid", [s_part], [sg])
        acts = tail.next_name(f"wns1_l{i}_acts")
        tail.node("Mul", [th, sg], [acts])

        rs_w = tail.add_float_weight(
            f"wns1.enc.res_skip_layers.{i}.weight",
            _get_folded_weight(pth_sd, f"wns1.enc.res_skip_layers.{i}"),
        )
        rs_b = tail.add_float_weight(
            f"wns1.enc.res_skip_layers.{i}.bias",
            _get_tensor(pth_sd, f"wns1.enc.res_skip_layers.{i}.bias"),
        )
        rs = tail.next_name(f"wns1_l{i}_rs")
        tail.node("Conv", [acts, rs_w, rs_b], [rs])

        if i < n_layers - 1:
            res_a, skip_a = tail.next_name(f"wns1_l{i}_res"), tail.next_name(f"wns1_l{i}_skip")
            tail.node("Split", [rs, split_2h], [res_a, skip_a], axis=1)
            x_next = tail.next_name(f"wns1_l{i}_x")
            tail.node("Add", [x, res_a], [x_next])
            x = x_next
            if wn_output is None:
                wn_output = skip_a
            else:
                out_next = tail.next_name(f"wns1_l{i}_out")
                tail.node("Add", [wn_output, skip_a], [out_next])
                wn_output = out_next
        else:
            if wn_output is None:
                wn_output = rs
            else:
                out_next = tail.next_name(f"wns1_l{i}_out")
                tail.node("Add", [wn_output, rs], [out_next])
                wn_output = out_next

    assert wn_output is not None
    proj_w = tail.add_float_weight("wns1.proj.weight", _get_tensor(pth_sd, "wns1.proj.weight"))
    proj_b = tail.add_float_weight("wns1.proj.bias", _get_tensor(pth_sd, "wns1.proj.bias"))
    tail.node("Conv", [wn_output, proj_w, proj_b], ["fea"])

    encp_onnx_path = os.path.join(output_dir, "v4_encp_fp32.onnx")
    _write_pruned_model_with_weights(
        tmpl,
        encp_nodes_clean,
        encp_tensors,
        pth_sd,
        inputs=[
            tmpl_inputs["text_seq"],
            tmpl_inputs["pred_semantic"],
            helper.make_tensor_value_info("ge", TensorProto.FLOAT, [1, 512, 1]),
        ],
        outputs=[helper.make_tensor_value_info("fea", TensorProto.FLOAT, [1, hidden_ch, "fea_len"])],
        onnx_path=encp_onnx_path,
        bin_filename=encp_bin_name,
        bin_path=encp_bin_path,
        extra_nodes=tail.nodes,
        extra_inits=tail.initializers,
        extra_fp16_chunks=tail._fp16_chunks,
        extra_fp32_byte_offset=tail._fp32_byte_offset,
        graph_name="v4_encp",
    )
    return ref_onnx_path, encp_onnx_path


# ---------------------------------------------------------------------------
# 3 & 4. CFM Static Conditioner (`cfm_cond`) and 22-Layer DiT Step (`cfm_dit`)
# ---------------------------------------------------------------------------

def _emit_timestep_embedding(
    b: _ExternalFP16Builder,
    t_in: str,
    pth_sd: Mapping[str, Any],
    prefix: str,
    freq_dim: int = 256,
) -> str:
    half_dim = freq_dim // 2
    emb_scale = math.log(10000.0) / float(half_dim - 1)
    freqs = (1000.0 * np.exp(np.arange(half_dim, dtype=np.float64) * (-emb_scale))).astype(np.float32)[None, :]
    c_freqs = b.add_float_weight(f"{prefix}.sinus_freqs", freqs, force_inline=True)
    c_ax1 = b.add_const("_ax_1", np.array([1], dtype=np.int64))

    t_2d = b.next_name(f"{prefix}_t2d")
    b.node("Unsqueeze", [t_in, c_ax1], [t_2d])
    angles = b.next_name(f"{prefix}_ang")
    b.node("Mul", [t_2d, c_freqs], [angles])
    s = b.next_name(f"{prefix}_sin")
    c = b.next_name(f"{prefix}_cos")
    b.node("Sin", [angles], [s])
    b.node("Cos", [angles], [c])
    sinus = b.next_name(f"{prefix}_sinus")
    b.node("Concat", [s, c], [sinus], axis=-1)

    h0 = b.linear(
        sinus,
        _get_tensor(pth_sd, f"{prefix}.time_mlp.0.weight"),
        _get_tensor(pth_sd, f"{prefix}.time_mlp.0.bias"),
        f"{prefix}.mlp0",
    )
    h1 = b.silu(h0, f"{prefix}_silu")
    return b.linear(
        h1,
        _get_tensor(pth_sd, f"{prefix}.time_mlp.2.weight"),
        _get_tensor(pth_sd, f"{prefix}.time_mlp.2.bias"),
        f"{prefix}.mlp2",
    )


def _emit_partial_rope(
    b: _ExternalFP16Builder,
    x: str,
    rope_cos: str,
    rope_sin: str,
    rot_dim: int,
    full_dim: int,
    prefix: str,
) -> str:
    """Exact upstream `x_transformers.apply_rotary_pos_emb` on `[B, N, full_dim]` with `[1, N, rot_dim]`."""
    c_split = b.add_const(f"_rope_split_{rot_dim}_{full_dim}", np.array([rot_dim, full_dim - rot_dim], dtype=np.int64))
    c_shape_pairs = b.add_const(f"_rope_pairs_{rot_dim}", np.array([0, 0, rot_dim // 2, 2], dtype=np.int64))
    c_shape_flat = b.add_const(f"_rope_flat_{rot_dim}", np.array([0, 0, rot_dim], dtype=np.int64))
    c_split_11 = b.add_const("_rope_split_11", np.array([1, 1], dtype=np.int64))

    x_rot, x_pass = b.next_name(f"{prefix}_rot"), b.next_name(f"{prefix}_pass")
    b.node("Split", [x, c_split], [x_rot, x_pass], axis=-1)

    pairs = b.next_name(f"{prefix}_pairs")
    b.node("Reshape", [x_rot, c_shape_pairs], [pairs])
    x1, x2 = b.next_name(f"{prefix}_x1"), b.next_name(f"{prefix}_x2")
    b.node("Split", [pairs, c_split_11], [x1, x2], axis=-1)
    neg_x2 = b.next_name(f"{prefix}_nx2")
    b.node("Neg", [x2], [neg_x2])
    swapped = b.next_name(f"{prefix}_swap")
    b.node("Concat", [neg_x2, x1], [swapped], axis=-1)
    rot_half = b.next_name(f"{prefix}_rh")
    b.node("Reshape", [swapped, c_shape_flat], [rot_half])

    p_cos = b.next_name(f"{prefix}_pcos")
    p_sin = b.next_name(f"{prefix}_psin")
    b.node("Mul", [x_rot, rope_cos], [p_cos])
    b.node("Mul", [rot_half, rope_sin], [p_sin])
    rotated = b.next_name(f"{prefix}_out_rot")
    b.node("Add", [p_cos, p_sin], [rotated])

    if full_dim == rot_dim:
        return rotated
    full_out = b.next_name(f"{prefix}_out")
    b.node("Concat", [rotated, x_pass], [full_out], axis=-1)
    return full_out


def build_cfm_dit_models(
    pth_sd: Mapping[str, Any],
    output_dir: str,
    *,
    use_step_embedding: bool,
) -> Tuple[str, str, Dict[str, Any]]:
    """Build `cfm_cond_fp32.onnx` (static conditioner) and `cfm_dit_fp32.onnx` (DiT step model)."""
    os.makedirs(output_dir, exist_ok=True)
    est = "cfm.estimator"

    # Infer exact DiT hyperparameters directly from checkpoint tensors (supports synthetic & real sizes!)
    proj_in_w = _get_tensor(pth_sd, f"{est}.input_embed.proj.weight")  # [dim, mel_dim*2 + text_dim]
    proj_in_b = _get_tensor(pth_sd, f"{est}.input_embed.proj.bias")    # [dim]
    proj_out_w = _get_tensor(pth_sd, f"{est}.proj_out.weight")         # [mel_dim, dim]
    proj_out_b = _get_tensor(pth_sd, f"{est}.proj_out.bias")           # [mel_dim]

    dim = int(proj_in_w.shape[0])
    mel_dim = int(proj_out_w.shape[0])
    text_dim = int(proj_in_w.shape[1]) - 2 * mel_dim

    conv_layers = 0
    while _get_optional_tensor(pth_sd, f"{est}.text_embed.text_blocks.{conv_layers}.dwconv.weight") is not None:
        conv_layers += 1

    depth = 0
    while _get_optional_tensor(pth_sd, f"{est}.transformer_blocks.{depth}.attn.to_q.weight") is not None:
        depth += 1
    if depth == 0:
        raise KeyError("No DiT transformer_blocks found under 'cfm.estimator.transformer_blocks.*'.")

    to_q_w0 = _get_tensor(pth_sd, f"{est}.transformer_blocks.0.attn.to_q.weight")
    inner_dim = int(to_q_w0.shape[0])
    # Upstream uses dim_head=64 (16 heads for dim=1024); infer safely for smaller synthetic test models
    dim_head = 64 if (inner_dim % 64 == 0) else max(8, inner_dim // 4)
    heads = inner_dim // dim_head

    conv_pos_w0 = _get_tensor(pth_sd, f"{est}.input_embed.conv_pos_embed.conv1d.0.weight")
    conv_pos_groups = dim // int(conv_pos_w0.shape[1])
    conv_pos_kernel = int(conv_pos_w0.shape[2])

    time_mlp0_w = _get_tensor(pth_sd, f"{est}.time_embed.time_mlp.0.weight")
    freq_embed_dim = int(time_mlp0_w.shape[1])

    # =========================================================================
    # Graph A: cfm_cond_fp32.onnx (prompt_x [1, mel_dim, T], mu [1, text_dim, T])
    #          -> (static_cond [1, T, dim], static_neg_cond [1, T, dim])
    # =========================================================================
    cond_bin_name = "cfm_cond_fp16.bin"
    cond_bin_path = os.path.join(output_dir, cond_bin_name)
    cb = _ExternalFP16Builder(cond_bin_name, cond_bin_path)

    text_t = cb.next_name("mu_t")
    cond_t = cb.next_name("prompt_t")
    cb.node("Transpose", ["mu"], [text_t], perm=[0, 2, 1])
    cb.node("Transpose", ["prompt_x"], [cond_t], perm=[0, 2, 1])

    if conv_layers > 0:
        max_pos = 4096
        freqs_cis = precompute_text_freqs_cis(dim=text_dim, max_pos=max_pos)
        fc_name = cb.add_float_weight("text_embed.freqs_cis", freqs_cis)
        c_zero = cb.add_const("_c_i64_0", np.array(0, dtype=np.int64))
        c_one = cb.add_const("_c_i64_1", np.array(1, dtype=np.int64))
        c_max = cb.add_const("_c_max_pos", np.array(max_pos - 1, dtype=np.int64))
        c_ax0 = cb.add_const("_c_ax0", np.array([0], dtype=np.int64))
        c_ax1 = cb.add_const("_c_ax1", np.array([1], dtype=np.int64))
        c_axm1 = cb.add_const("_c_axm1", np.array([-1], dtype=np.int64))
        c_eps6 = cb.add_const("_c_eps6", np.array(1e-6, dtype=np.float32))
        c_eps12 = cb.add_const("_c_eps12", np.array(1e-12, dtype=np.float32))

        shp = cb.next_name("txt_shp")
        seq_len = cb.next_name("seq_len")
        rng = cb.next_name("pos_rng")
        pos_idx = cb.next_name("pos_idx")
        pos_emb_2d = cb.next_name("pos_emb_2d")
        pos_emb = cb.next_name("pos_emb")
        cb.node("Shape", [text_t], [shp])
        cb.node("Gather", [shp, c_one], [seq_len], axis=0)
        cb.node("Range", [c_zero, seq_len, c_one], [rng])
        cb.node("Min", [rng, c_max], [pos_idx])
        cb.node("Gather", [fc_name, pos_idx], [pos_emb_2d], axis=0)
        cb.node("Unsqueeze", [pos_emb_2d, c_ax0], [pos_emb])

        t_cur = cb.next_name("text_with_pos")
        cb.node("Add", [text_t, pos_emb], [t_cur])

        for blk_idx in range(conv_layers):
            bp = f"{est}.text_embed.text_blocks.{blk_idx}"
            res = t_cur
            ht = cb.next_name(f"cnv{blk_idx}_t1")
            cb.node("Transpose", [t_cur], [ht], perm=[0, 2, 1])
            dw_w = _get_tensor(pth_sd, f"{bp}.dwconv.weight")
            dw_b = _get_tensor(pth_sd, f"{bp}.dwconv.bias")
            dw_k = int(dw_w.shape[2])
            dw_pad = (dw_k - 1) // 2
            dw_wn = cb.add_float_weight(f"{bp}.dwconv.weight", dw_w)
            dw_bn = cb.add_float_weight(f"{bp}.dwconv.bias", dw_b)
            dw_out = cb.next_name(f"cnv{blk_idx}_dw")
            cb.node("Conv", [ht, dw_wn, dw_bn], [dw_out], group=text_dim, pads=[dw_pad, dw_pad])

            hn = cb.next_name(f"cnv{blk_idx}_t2")
            cb.node("Transpose", [dw_out], [hn], perm=[0, 2, 1])
            ln_w = cb.add_float_weight(f"{bp}.norm.weight", _get_tensor(pth_sd, f"{bp}.norm.weight"))
            ln_b = cb.add_float_weight(f"{bp}.norm.bias", _get_tensor(pth_sd, f"{bp}.norm.bias"))
            normed = cb.next_name(f"cnv{blk_idx}_ln")
            cb.node("LayerNormalization", [hn, ln_w, ln_b], [normed], axis=-1, epsilon=1e-6)

            pw1 = cb.linear(
                normed,
                _get_tensor(pth_sd, f"{bp}.pwconv1.weight"),
                _get_tensor(pth_sd, f"{bp}.pwconv1.bias"),
                f"{bp}.pwconv1",
            )
            act = cb.gelu_exact(pw1, f"cnv{blk_idx}_gelu")

            # GRN: Gx = norm(x, p=2, dim=1, keepdim=True); Nx = Gx / (mean(Gx, -1, keepdim=True) + 1e-6)
            sq = cb.next_name(f"cnv{blk_idx}_sq")
            ssum = cb.next_name(f"cnv{blk_idx}_ssum")
            ssum_e = cb.next_name(f"cnv{blk_idx}_ssume")
            gx = cb.next_name(f"cnv{blk_idx}_gx")
            gx_m = cb.next_name(f"cnv{blk_idx}_gxm")
            gx_me = cb.next_name(f"cnv{blk_idx}_gxme")
            nx = cb.next_name(f"cnv{blk_idx}_nx")
            cb.node("Mul", [act, act], [sq])
            cb.node("ReduceSum", [sq, c_ax1], [ssum], keepdims=1)
            cb.node("Add", [ssum, c_eps12], [ssum_e])
            cb.node("Sqrt", [ssum_e], [gx])
            cb.node("ReduceMean", [gx], [gx_m], axes=[-1], keepdims=1)
            cb.node("Add", [gx_m, c_eps6], [gx_me])
            cb.node("Div", [gx, gx_me], [nx])

            grn_g = cb.add_float_weight(f"{bp}.grn.gamma", _get_tensor(pth_sd, f"{bp}.grn.gamma"))
            grn_b = cb.add_float_weight(f"{bp}.grn.beta", _get_tensor(pth_sd, f"{bp}.grn.beta"))
            xnx = cb.next_name(f"cnv{blk_idx}_xnx")
            gxnx = cb.next_name(f"cnv{blk_idx}_gxnx")
            gxnx_b = cb.next_name(f"cnv{blk_idx}_gxnxb")
            grn_out = cb.next_name(f"cnv{blk_idx}_grn")
            cb.node("Mul", [act, nx], [xnx])
            cb.node("Mul", [grn_g, xnx], [gxnx])
            cb.node("Add", [gxnx, grn_b], [gxnx_b])
            cb.node("Add", [gxnx_b, act], [grn_out])

            pw2 = cb.linear(
                grn_out,
                _get_tensor(pth_sd, f"{bp}.pwconv2.weight"),
                _get_tensor(pth_sd, f"{bp}.pwconv2.bias"),
                f"{bp}.pwconv2",
            )
            t_cur = cb.next_name(f"cnv{blk_idx}_res")
            cb.node("Add", [res, pw2], [t_cur])
    else:
        t_cur = text_t

    # Split input_embed.proj: W[:, :mel_dim] goes to cfm_dit; W[:, mel_dim:2*mel_dim] & W[:, 2*mel_dim:] stay here
    w_cond_nk = proj_in_w[:, mel_dim : 2 * mel_dim]   # [dim, mel_dim]
    w_text_nk = proj_in_w[:, 2 * mel_dim :]           # [dim, text_dim]
    # static_neg_cond = text_embed @ W_text^T + bias
    neg_out = cb.linear(t_cur, w_text_nk, proj_in_b, f"{est}.input_embed.proj_text")
    cb.node("Identity", [neg_out], ["static_neg_cond"])
    # static_cond = static_neg_cond + cond @ W_cond^T
    cond_part = cb.linear(cond_t, w_cond_nk, None, f"{est}.input_embed.proj_cond")
    cb.node("Add", [neg_out, cond_part], ["static_cond"])

    cond_onnx_path = os.path.join(output_dir, "cfm_cond_fp32.onnx")
    cb.save(
        cond_onnx_path,
        graph_name="cfm_cond",
        inputs=[
            helper.make_tensor_value_info("prompt_x", TensorProto.FLOAT, [1, mel_dim, "T"]),
            helper.make_tensor_value_info("mu", TensorProto.FLOAT, [1, text_dim, "T"]),
        ],
        outputs=[
            helper.make_tensor_value_info("static_cond", TensorProto.FLOAT, [1, "T", dim]),
            helper.make_tensor_value_info("static_neg_cond", TensorProto.FLOAT, [1, "T", dim]),
        ],
    )

    # =========================================================================
    # Graph B: cfm_dit_fp32.onnx (DiT single ODE step)
    # =========================================================================
    dit_bin_name = "cfm_dit_fp16.bin"
    dit_bin_path = os.path.join(output_dir, dit_bin_name)
    db = _ExternalFP16Builder(dit_bin_name, dit_bin_path)

    # 1) Timestep (+ optional dt step) embedding
    t_emb = _emit_timestep_embedding(db, "t", pth_sd, f"{est}.time_embed", freq_dim=freq_embed_dim)
    if use_step_embedding:
        dt_emb = _emit_timestep_embedding(db, "dt", pth_sd, f"{est}.d_embed", freq_dim=freq_embed_dim)
        t_sum = db.next_name("t_plus_dt")
        db.node("Add", [t_emb, dt_emb], [t_sum])
        t_emb = t_sum
    t_silu = db.silu(t_emb, "t_emb_silu")

    # 2) Input projection x @ W_x^T + static_cond + ConvPositionEmbedding
    x_t = db.next_name("x_t")
    db.node("Transpose", ["x"], [x_t], perm=[0, 2, 1])
    w_x_nk = proj_in_w[:, :mel_dim]
    x_proj = db.linear(x_t, w_x_nk, None, f"{est}.input_embed.proj_x")
    h = db.next_name("x_plus_static")
    db.node("Add", [x_proj, "static_cond"], [h])

    # ConvPositionEmbedding(dim, kernel_size=31, groups=16)
    cp_in = db.next_name("convpos_in")
    db.node("Transpose", [h], [cp_in], perm=[0, 2, 1])
    cp_pad = (conv_pos_kernel - 1) // 2
    cp_w0 = db.add_float_weight(f"{est}.input_embed.conv_pos_embed.conv1d.0.weight", conv_pos_w0)
    cp_b0 = db.add_float_weight(
        f"{est}.input_embed.conv_pos_embed.conv1d.0.bias",
        _get_tensor(pth_sd, f"{est}.input_embed.conv_pos_embed.conv1d.0.bias"),
    )
    cp_0 = db.next_name("convpos_0")
    db.node("Conv", [cp_in, cp_w0, cp_b0], [cp_0], group=conv_pos_groups, pads=[cp_pad, cp_pad])
    cp_m0 = db.mish(cp_0, "convpos_m0")

    cp_w2 = db.add_float_weight(
        f"{est}.input_embed.conv_pos_embed.conv1d.2.weight",
        _get_tensor(pth_sd, f"{est}.input_embed.conv_pos_embed.conv1d.2.weight"),
    )
    cp_b2 = db.add_float_weight(
        f"{est}.input_embed.conv_pos_embed.conv1d.2.bias",
        _get_tensor(pth_sd, f"{est}.input_embed.conv_pos_embed.conv1d.2.bias"),
    )
    cp_2 = db.next_name("convpos_2")
    db.node("Conv", [cp_m0, cp_w2, cp_b2], [cp_2], group=conv_pos_groups, pads=[cp_pad, cp_pad])
    cp_m2 = db.mish(cp_2, "convpos_m2")
    cp_out = db.next_name("convpos_out")
    db.node("Transpose", [cp_m2], [cp_out], perm=[0, 2, 1])
    h_next = db.next_name("h_in")
    db.node("Add", [h, cp_out], [h_next])
    h = h_next

    # Shared constants for AdaLN + DiTBlocks
    c_ones = db.add_float_weight("_ln_ones", np.ones((dim,), dtype=np.float32), force_inline=True)
    c_zeros = db.add_float_weight("_ln_zeros", np.zeros((dim,), dtype=np.float32), force_inline=True)
    c_one_f = db.add_const("_c_one_f", np.array(1.0, dtype=np.float32))
    c_ax1 = db.add_const("_ax_1", np.array([1], dtype=np.int64))
    c_split6 = db.add_const("_split6", np.array([dim] * 6, dtype=np.int64))
    c_split2 = db.add_const("_split2", np.array([dim, dim], dtype=np.int64))

    # 3) Transformer DiT blocks
    for i in range(depth):
        bp = f"{est}.transformer_blocks.{i}"
        mod = db.linear(
            t_silu,
            _get_tensor(pth_sd, f"{bp}.attn_norm.linear.weight"),
            _get_tensor(pth_sd, f"{bp}.attn_norm.linear.bias"),
            f"{bp}.attn_norm.linear",
        )
        mod_3d = db.next_name(f"b{i}_mod3d")
        db.node("Unsqueeze", [mod, c_ax1], [mod_3d])
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            db.next_name(f"b{i}_{k}")
            for k in ("sh_msa", "sc_msa", "gt_msa", "sh_mlp", "sc_mlp", "gt_mlp")
        ]
        db.node("Split", [mod_3d, c_split6], [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp], axis=-1)

        # AdaLN 1
        ln1 = db.next_name(f"b{i}_ln1")
        db.node("LayerNormalization", [h, c_ones, c_zeros], [ln1], axis=-1, epsilon=1e-6)
        sc1 = db.next_name(f"b{i}_sc1")
        db.node("Add", [c_one_f, scale_msa], [sc1])
        m1 = db.next_name(f"b{i}_m1")
        db.node("Mul", [ln1, sc1], [m1])
        norm1 = db.next_name(f"b{i}_norm1")
        db.node("Add", [m1, shift_msa], [norm1])

        # Self-Attention with exact 64-dim partial RoPE + fused com.microsoft.MultiHeadAttention
        q = db.linear(
            norm1,
            _get_tensor(pth_sd, f"{bp}.attn.to_q.weight"),
            _get_tensor(pth_sd, f"{bp}.attn.to_q.bias"),
            f"{bp}.attn.to_q",
        )
        k = db.linear(
            norm1,
            _get_tensor(pth_sd, f"{bp}.attn.to_k.weight"),
            _get_tensor(pth_sd, f"{bp}.attn.to_k.bias"),
            f"{bp}.attn.to_k",
        )
        v = db.linear(
            norm1,
            _get_tensor(pth_sd, f"{bp}.attn.to_v.weight"),
            _get_tensor(pth_sd, f"{bp}.attn.to_v.bias"),
            f"{bp}.attn.to_v",
        )
        q = _emit_partial_rope(db, q, "rope_cos", "rope_sin", dim_head, inner_dim, f"b{i}_rq")
        k = _emit_partial_rope(db, k, "rope_cos", "rope_sin", dim_head, inner_dim, f"b{i}_rk")

        mha = db.next_name(f"b{i}_mha")
        db.node("MultiHeadAttention", [q, k, v], [mha], domain="com.microsoft", num_heads=heads)

        attn_out = db.linear(
            mha,
            _get_tensor(pth_sd, f"{bp}.attn.to_out.0.weight"),
            _get_tensor(pth_sd, f"{bp}.attn.to_out.0.bias"),
            f"{bp}.attn.to_out.0",
        )
        gated_attn = db.next_name(f"b{i}_gattn")
        db.node("Mul", [gate_msa, attn_out], [gated_attn])
        h_mid = db.next_name(f"b{i}_hmid")
        db.node("Add", [h, gated_attn], [h_mid])

        # AdaLN 2 + FeedForward (tanh GELU)
        ln2 = db.next_name(f"b{i}_ln2")
        db.node("LayerNormalization", [h_mid, c_ones, c_zeros], [ln2], axis=-1, epsilon=1e-6)
        sc2 = db.next_name(f"b{i}_sc2")
        db.node("Add", [c_one_f, scale_mlp], [sc2])
        m2 = db.next_name(f"b{i}_m2")
        db.node("Mul", [ln2, sc2], [m2])
        norm2 = db.next_name(f"b{i}_norm2")
        db.node("Add", [m2, shift_mlp], [norm2])

        ff1 = db.linear(
            norm2,
            _get_tensor(pth_sd, f"{bp}.ff.ff.0.0.weight"),
            _get_tensor(pth_sd, f"{bp}.ff.ff.0.0.bias"),
            f"{bp}.ff.0",
        )
        ff_act = db.gelu_tanh(ff1, f"b{i}_gelu")
        ff2 = db.linear(
            ff_act,
            _get_tensor(pth_sd, f"{bp}.ff.ff.2.weight"),
            _get_tensor(pth_sd, f"{bp}.ff.ff.2.bias"),
            f"{bp}.ff.2",
        )
        gated_ff = db.next_name(f"b{i}_gff")
        db.node("Mul", [gate_mlp, ff2], [gated_ff])
        h = db.next_name(f"b{i}_hout")
        db.node("Add", [h_mid, gated_ff], [h])

    # 4) AdaLayerNormZero_Final (NOTE: chunk order is scale, shift!) + proj_out
    mod_f = db.linear(
        t_silu,
        _get_tensor(pth_sd, f"{est}.norm_out.linear.weight"),
        _get_tensor(pth_sd, f"{est}.norm_out.linear.bias"),
        f"{est}.norm_out.linear",
    )
    mod_f3d = db.next_name("norm_out_3d")
    db.node("Unsqueeze", [mod_f, c_ax1], [mod_f3d])
    scale_f, shift_f = db.next_name("norm_out_sc"), db.next_name("norm_out_sh")
    db.node("Split", [mod_f3d, c_split2], [scale_f, shift_f], axis=-1)

    ln_f = db.next_name("norm_out_ln")
    db.node("LayerNormalization", [h, c_ones, c_zeros], [ln_f], axis=-1, epsilon=1e-6)
    sc_f1 = db.next_name("norm_out_sc1")
    db.node("Add", [c_one_f, scale_f], [sc_f1])
    mf = db.next_name("norm_out_mul")
    db.node("Mul", [ln_f, sc_f1], [mf])
    h_final = db.next_name("norm_out_final")
    db.node("Add", [mf, shift_f], [h_final])

    proj_out = db.linear(h_final, proj_out_w, proj_out_b, f"{est}.proj_out")
    db.node("Transpose", [proj_out], ["v_pred"], perm=[0, 2, 1])

    dit_inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, mel_dim, "T"]),
        helper.make_tensor_value_info("static_cond", TensorProto.FLOAT, [1, "T", dim]),
        helper.make_tensor_value_info("t", TensorProto.FLOAT, [1]),
    ]
    if use_step_embedding:
        dit_inputs.append(helper.make_tensor_value_info("dt", TensorProto.FLOAT, [1]))
    dit_inputs.extend([
        helper.make_tensor_value_info("rope_cos", TensorProto.FLOAT, [1, "T", dim_head]),
        helper.make_tensor_value_info("rope_sin", TensorProto.FLOAT, [1, "T", dim_head]),
    ])

    dit_onnx_path = os.path.join(output_dir, "cfm_dit_fp32.onnx")
    db.save(
        dit_onnx_path,
        graph_name="cfm_dit",
        inputs=dit_inputs,
        outputs=[helper.make_tensor_value_info("v_pred", TensorProto.FLOAT, [1, mel_dim, "T"])],
    )

    dit_meta = {
        "dim": dim,
        "depth": depth,
        "heads": heads,
        "dim_head": dim_head,
        "mel_dim": mel_dim,
        "text_dim": text_dim,
        "conv_layers": conv_layers,
        "use_step_embedding": use_step_embedding,
    }
    return cond_onnx_path, dit_onnx_path, dit_meta


# ---------------------------------------------------------------------------
# 5. 48kHz HiFi-GAN Generator Vocoder (shared architecture for V4 & V5)
# ---------------------------------------------------------------------------

def build_hifigan_vocoder_model(
    vocoder_sd: Mapping[str, Any],
    output_dir: str,
    *,
    upsample_rates: Sequence[int] = (10, 6, 2, 2, 2),
    upsample_kernel_sizes: Sequence[int] = (20, 12, 4, 4, 4),
    resblock_kernel_sizes: Sequence[int] = (3, 7, 11),
    resblock_dilation_sizes: Sequence[Sequence[int]] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
) -> str:
    """Build exact 48kHz HiFi-GAN Generator ONNX (`vocoder_fp32.onnx` + `vocoder_fp16.bin`)."""
    os.makedirs(output_dir, exist_ok=True)
    bin_name = "vocoder_fp16.bin"
    bin_path = os.path.join(output_dir, bin_name)
    vb = _ExternalFP16Builder(bin_name, bin_path)

    # Infer actual stage count & kernel count from state dict (supports full 5-stage or compact test models)
    num_ups = 0
    while (
        _get_optional_tensor(vocoder_sd, f"ups.{num_ups}.bias") is not None
        or _get_optional_tensor(vocoder_sd, f"ups.{num_ups}.weight") is not None
        or _get_optional_tensor(vocoder_sd, f"ups.{num_ups}.weight_v") is not None
    ):
        num_ups += 1
    if num_ups == 0:
        raise KeyError("Invalid HiFi-GAN vocoder checkpoint: missing 'ups.*' weights.")

    conv_pre_w = _get_folded_weight(vocoder_sd, "conv_pre")
    conv_pre_b = _get_optional_tensor(vocoder_sd, "conv_pre.bias")
    in_ch = int(conv_pre_w.shape[1])
    k_pre = int(conv_pre_w.shape[2])
    pad_pre = (k_pre - 1) // 2

    w_pre = vb.add_float_weight("conv_pre.weight", conv_pre_w)
    pre_inputs = ["mel", w_pre]
    if conv_pre_b is not None:
        pre_inputs.append(vb.add_float_weight("conv_pre.bias", conv_pre_b))
    x = vb.next_name("conv_pre")
    vb.node("Conv", pre_inputs, [x], pads=[pad_pre, pad_pre])

    num_kernels = len(resblock_kernel_sizes)
    c_inv_nk = vb.add_const("_inv_num_kernels", np.array(1.0 / float(num_kernels), dtype=np.float32))

    for i in range(num_ups):
        x_act = vb.next_name(f"up{i}_lrelu")
        vb.node("LeakyRelu", [x], [x_act], alpha=0.1)

        up_w_arr = _get_folded_weight(vocoder_sd, f"ups.{i}")
        up_b_arr = _get_optional_tensor(vocoder_sd, f"ups.{i}.bias")
        k_up = int(up_w_arr.shape[2])
        u_up = int(upsample_rates[i]) if i < len(upsample_rates) else max(1, k_up // 2)
        pad_up = (k_up - u_up) // 2

        up_w = vb.add_float_weight(f"ups.{i}.weight", up_w_arr)
        up_inputs = [x_act, up_w]
        if up_b_arr is not None:
            up_inputs.append(vb.add_float_weight(f"ups.{i}.bias", up_b_arr))
        x_up = vb.next_name(f"up{i}_out")
        vb.node("ConvTranspose", up_inputs, [x_up], strides=[u_up], pads=[pad_up, pad_up])

        xs: Optional[str] = None
        for j in range(num_kernels):
            rb_idx = i * num_kernels + j
            rb_x = x_up
            dils = resblock_dilation_sizes[j]
            for m, d in enumerate(dils):
                c1_w_arr = _get_folded_weight(vocoder_sd, f"resblocks.{rb_idx}.convs1.{m}")
                c1_b_arr = _get_optional_tensor(vocoder_sd, f"resblocks.{rb_idx}.convs1.{m}.bias")
                k_rb = int(c1_w_arr.shape[2])
                p1 = (k_rb * d - d) // 2

                xt = vb.next_name(f"rb{rb_idx}_m{m}_a1")
                vb.node("LeakyRelu", [rb_x], [xt], alpha=0.1)
                c1_in = [xt, vb.add_float_weight(f"resblocks.{rb_idx}.convs1.{m}.weight", c1_w_arr)]
                if c1_b_arr is not None:
                    c1_in.append(vb.add_float_weight(f"resblocks.{rb_idx}.convs1.{m}.bias", c1_b_arr))
                xt1 = vb.next_name(f"rb{rb_idx}_m{m}_c1")
                vb.node("Conv", c1_in, [xt1], dilations=[d], pads=[p1, p1])

                xt2_a = vb.next_name(f"rb{rb_idx}_m{m}_a2")
                vb.node("LeakyRelu", [xt1], [xt2_a], alpha=0.1)

                c2_w_arr = _get_folded_weight(vocoder_sd, f"resblocks.{rb_idx}.convs2.{m}")
                c2_b_arr = _get_optional_tensor(vocoder_sd, f"resblocks.{rb_idx}.convs2.{m}.bias")
                p2 = (k_rb - 1) // 2
                c2_in = [xt2_a, vb.add_float_weight(f"resblocks.{rb_idx}.convs2.{m}.weight", c2_w_arr)]
                if c2_b_arr is not None:
                    c2_in.append(vb.add_float_weight(f"resblocks.{rb_idx}.convs2.{m}.bias", c2_b_arr))
                xt2 = vb.next_name(f"rb{rb_idx}_m{m}_c2")
                vb.node("Conv", c2_in, [xt2], dilations=[1], pads=[p2, p2])

                rb_next = vb.next_name(f"rb{rb_idx}_m{m}_res")
                vb.node("Add", [xt2, rb_x], [rb_next])
                rb_x = rb_next

            if xs is None:
                xs = rb_x
            else:
                xs_next = vb.next_name(f"up{i}_xs{j}")
                vb.node("Add", [xs, rb_x], [xs_next])
                xs = xs_next

        assert xs is not None
        x = vb.next_name(f"up{i}_avg")
        vb.node("Mul", [xs, c_inv_nk], [x])

    # Final activation matches upstream `Generator.forward`: `F.leaky_relu(x)` -> default alpha=0.01!
    x_post_a = vb.next_name("post_lrelu")
    vb.node("LeakyRelu", [x], [x_post_a], alpha=0.01)

    cp_w_arr = _get_folded_weight(vocoder_sd, "conv_post")
    cp_b_arr = _get_optional_tensor(vocoder_sd, "conv_post.bias")
    k_post = int(cp_w_arr.shape[2])
    pad_post = (k_post - 1) // 2
    cp_in = [x_post_a, vb.add_float_weight("conv_post.weight", cp_w_arr)]
    if cp_b_arr is not None:
        cp_in.append(vb.add_float_weight("conv_post.bias", cp_b_arr))
    x_post = vb.next_name("conv_post")
    vb.node("Conv", cp_in, [x_post], pads=[pad_post, pad_post])
    vb.node("Tanh", [x_post], ["audio"])

    vocoder_onnx_path = os.path.join(output_dir, "vocoder_fp32.onnx")
    vb.save(
        vocoder_onnx_path,
        graph_name="hifigan_48k_vocoder",
        inputs=[helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, in_ch, "T_mel"])],
        outputs=[helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "T_wav"])],
    )
    return vocoder_onnx_path
