"""CPU-oriented ONNX Runtime session tuning and in-memory graph optimization.

Optimizations provided:
1. Per-role CPU thread tuning (physical core detection, smaller thread count for
   batch=1 single-token autoregressive decoding to avoid barrier overhead, fuller
   physical-core parallelism for prefill / VITS convolutions) + denormal-as-zero.
2. Zero-copy memmap streaming of FP16 external `.bin` weights (avoids allocating
   multiple full-file FP32 buffers during model load).
3. Transformer graph fusion for GPT-SoVITS T2S decoders (`t2s_first_stage_decoder`
   and `t2s_stage_decoder`):
   - Fuses 17-node dynamic QKV slicing into a single `Split`.
   - Fuses 35-node decomposed 16-head self-attention into `com.microsoft.MultiHeadAttention`
     with zero-copy `[T, 1, 512] <-> [1, T, 512]` reshaping.
   - Fuses `Add + LayerNormalization` into `com.microsoft.SkipLayerNormalization`.
   - In default `int8` precision mode, quantizes all 97 constant linear projections
     per-column to symmetric INT8 using fused `com.microsoft.DynamicQuantizeMatMul`
     (with bias fusion and shared weight caching between first_stage & stage decoders).
   - In `fp32` precision mode, pre-folds `Transpose` weights while preserving exact FP32.
4. Lossless load-time folding of PyTorch `weight_norm` (`ReduceL2 -> Div -> Mul`) in VITS.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import math
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

logger = logging.getLogger(__name__)

# Valid precision modes for T2S decoders via GENIE_T2S_PRECISION
T2S_PRECISION_INT8 = "int8"
T2S_PRECISION_FP32 = "fp32"
T2S_PRECISION_RAW = "raw"

# Memory profiles via GENIE_MEMORY_PROFILE (or shorthand GENIE_LOW_MEMORY=1)
MEMORY_PROFILE_LOW = "low"
MEMORY_PROFILE_BALANCED = "balanced"
MEMORY_PROFILE_PERFORMANCE = "performance"

# Minimum tensor payload size (bytes) to offload from protobuf raw_data into ORT external initializers
_EXTERNAL_INIT_MIN_BYTES = 4096

_PHYSICAL_CORES_CACHE: Optional[int] = None
_LIBC_MALLOC_TRIM = None
_LIBC_MALLOC_TRIM_CHECKED = False


def _detect_cgroup_cpu_limit() -> Optional[int]:
    """Detect Linux container CPU quota from cgroup v2/v1 so Docker VPS won't oversubscribe threads."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        # cgroup v2: "<quota> <period>" or "max <period>"
        v2_path = "/sys/fs/cgroup/cpu.max"
        if os.path.isfile(v2_path):
            with open(v2_path, "r", encoding="utf-8") as f:
                parts = f.read().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, int(math.ceil(quota / period)))
        # cgroup v1 fallback
        q_path = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
        p_path = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
        if os.path.isfile(q_path) and os.path.isfile(p_path):
            with open(q_path, "r", encoding="utf-8") as f1, open(p_path, "r", encoding="utf-8") as f2:
                quota, period = int(f1.read().strip()), int(f2.read().strip())
            if quota > 0 and period > 0:
                return max(1, int(math.ceil(quota / period)))
    except Exception:
        return None
    return None


def detect_physical_cores() -> int:
    """Detect physical CPU core count (capped by Linux cgroup CPU quota when containerized)."""
    global _PHYSICAL_CORES_CACHE
    if _PHYSICAL_CORES_CACHE is not None:
        return _PHYSICAL_CORES_CACHE

    logical = os.cpu_count() or 2
    physical: Optional[int] = None

    try:
        if sys.platform.startswith("linux"):
            core_pairs = set()
            cpu_root = "/sys/devices/system/cpu"
            if os.path.isdir(cpu_root):
                for entry in os.listdir(cpu_root):
                    if entry.startswith("cpu") and entry[3:].isdigit():
                        topo_dir = os.path.join(cpu_root, entry, "topology")
                        core_id_path = os.path.join(topo_dir, "core_id")
                        pkg_id_path = os.path.join(topo_dir, "physical_package_id")
                        if os.path.isfile(core_id_path) and os.path.isfile(pkg_id_path):
                            with open(core_id_path, "r", encoding="utf-8") as f1, open(
                                pkg_id_path, "r", encoding="utf-8"
                            ) as f2:
                                core_pairs.add((f2.read().strip(), f1.read().strip()))
            if core_pairs:
                physical = len(core_pairs)
        elif sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=2).strip()
            if out.isdigit() and int(out) > 0:
                physical = int(out)
        elif sys.platform == "win32":
            # Query Windows GetLogicalProcessorInformation for RelationProcessorCore (0)
            class _ProcessorCore(ctypes.Structure):
                _fields_ = [("Flags", ctypes.c_ubyte)]

            class _NumaNode(ctypes.Structure):
                _fields_ = [("NodeNumber", ctypes.c_uint32)]

            class _CacheDescriptor(ctypes.Structure):
                _fields_ = [
                    ("Level", ctypes.c_ubyte),
                    ("Associativity", ctypes.c_ubyte),
                    ("LineSize", ctypes.c_uint16),
                    ("Size", ctypes.c_uint32),
                    ("Type", ctypes.c_int),
                ]

            class _InfoUnion(ctypes.Union):
                _fields_ = [
                    ("ProcessorCore", _ProcessorCore),
                    ("NumaNode", _NumaNode),
                    ("Cache", _CacheDescriptor),
                    ("Reserved", ctypes.c_uint64 * 2),
                ]

            class _SLPI(ctypes.Structure):
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("u", _InfoUnion),
                ]

            k32 = ctypes.windll.kernel32
            buf_len = ctypes.c_uint32(0)
            k32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                count = buf_len.value // ctypes.sizeof(_SLPI)
                arr = (_SLPI * count)()
                if k32.GetLogicalProcessorInformation(arr, ctypes.byref(buf_len)):
                    cores = sum(1 for item in arr if item.Relationship == 0)
                    if cores > 0:
                        physical = cores
    except Exception:
        physical = None

    if not physical or physical <= 0:
        physical = max(logical // 2, 1) if logical > 2 else logical

    effective = max(1, min(physical, logical))
    cgroup_limit = _detect_cgroup_cpu_limit()
    if cgroup_limit is not None:
        effective = max(1, min(effective, cgroup_limit))

    _PHYSICAL_CORES_CACHE = effective
    return _PHYSICAL_CORES_CACHE


def _parse_bool_env(name: str) -> Optional[bool]:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    return None


def get_memory_profile() -> str:
    """Resolve runtime memory profile: 'low', 'balanced' (default), or 'performance'."""
    raw = os.getenv("GENIE_MEMORY_PROFILE", "").strip().lower()
    if raw in {"low", "lite", "minimal", "eco", "small"}:
        return MEMORY_PROFILE_LOW
    if raw in {"performance", "perf", "fast", "high"}:
        return MEMORY_PROFILE_PERFORMANCE
    if raw in {"balanced", "default", "normal"}:
        return MEMORY_PROFILE_BALANCED
    if _parse_bool_env("GENIE_LOW_MEMORY") is True:
        return MEMORY_PROFILE_LOW
    return MEMORY_PROFILE_BALANCED


def is_low_memory_mode() -> bool:
    return get_memory_profile() == MEMORY_PROFILE_LOW


def should_use_cpu_mem_arena() -> bool:
    override = _parse_bool_env("GENIE_ORT_CPU_MEM_ARENA")
    if override is not None:
        return override
    return not is_low_memory_mode()


def should_use_mem_pattern() -> bool:
    override = _parse_bool_env("GENIE_ORT_MEM_PATTERN")
    if override is not None:
        return override
    return not is_low_memory_mode()


def should_shrink_arena(role: str = "default") -> bool:
    if not should_use_cpu_mem_arena():
        return False
    override = _parse_bool_env("GENIE_ORT_ARENA_SHRINKAGE")
    if override is not None:
        return override
    if get_memory_profile() == MEMORY_PROFILE_PERFORMANCE:
        return False
    return role != "t2s_stage"


def should_release_aux_models() -> bool:
    """Whether to release one-shot reference extractors (CN-HuBERT, SV) after extracting embeddings."""
    override = _parse_bool_env("GENIE_RELEASE_AUX_MODELS")
    if override is not None:
        return override
    return is_low_memory_mode()


def get_idle_unload_seconds() -> int:
    """Idle seconds before evicting cached ONNX sessions (0 = disabled)."""
    raw = os.getenv("GENIE_IDLE_UNLOAD_SECONDS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 300 if is_low_memory_mode() else 0


def get_max_cached_character_models() -> int:
    raw = os.getenv("Max_Cached_Character_Models", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 1 if is_low_memory_mode() else 3


def get_max_cached_reference_audio() -> int:
    raw = os.getenv("Max_Cached_Reference_Audio", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 4 if is_low_memory_mode() else 10


def should_use_external_initializers() -> bool:
    override = _parse_bool_env("GENIE_ORT_EXTERNAL_INITS")
    if override is not None:
        return override
    return True


def get_aux_model_precision(model_name: str = "aux") -> str:
    """Precision mode for auxiliary models ('roberta', 'hubert'): 'int8' or 'fp32'."""
    specific_env = f"GENIE_{model_name.upper()}_PRECISION"
    raw = os.getenv(specific_env, "").strip().lower() or os.getenv("GENIE_AUX_PRECISION", "").strip().lower()
    if raw in {"int8", "qint8", "dynamic"}:
        return T2S_PRECISION_INT8
    if raw in {"fp32", "float32", "raw", "off", "none", "0"}:
        return T2S_PRECISION_FP32
    return T2S_PRECISION_INT8 if is_low_memory_mode() else T2S_PRECISION_FP32


def trim_process_memory() -> bool:
    """Run Python GC and return freed native heap arenas to the OS (glibc malloc_trim on Linux)."""
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_CHECKED
    gc.collect()
    if not sys.platform.startswith("linux"):
        return False
    if not _LIBC_MALLOC_TRIM_CHECKED:
        _LIBC_MALLOC_TRIM_CHECKED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = fn
        except Exception:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            return bool(_LIBC_MALLOC_TRIM(0))
        except Exception:
            return False
    return False


def get_process_memory_mb() -> Dict[str, Optional[float]]:
    """Return current and peak resident set size (MB) with zero third-party dependencies."""
    rss_mb: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    try:
        if sys.platform.startswith("linux") and os.path.isfile("/proc/self/status"):
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                    elif line.startswith("VmHWM:"):
                        peak_rss_mb = round(int(line.split()[1]) / 1024.0, 1)
        elif sys.platform == "win32":
            class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                rss_mb = round(pmc.WorkingSetSize / 1048576.0, 1)
                peak_rss_mb = round(pmc.PeakWorkingSetSize / 1048576.0, 1)
        elif sys.platform == "darwin":
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF)
            peak_rss_mb = round(ru.ru_maxrss / 1048576.0, 1)
            rss_mb = peak_rss_mb
    except Exception:
        pass
    return {"rss_mb": rss_mb, "peak_rss_mb": peak_rss_mb}


def get_t2s_precision() -> str:
    """Resolve configured T2S precision mode: 'int8' (default), 'fp32', or 'raw'."""
    val = os.getenv("GENIE_T2S_PRECISION", T2S_PRECISION_INT8).strip().lower()
    if val in {"raw", "off", "none", "disabled", "0"}:
        return T2S_PRECISION_RAW
    if val in {"fp32", "float32"}:
        return T2S_PRECISION_FP32
    return T2S_PRECISION_INT8


def get_cfm_precision() -> str:
    """Resolve configured V4/V5 CFM DiT precision mode: 'int8' (default, ~3.8x less RAM) or 'fp32'."""
    val = os.getenv("GENIE_CFM_PRECISION", T2S_PRECISION_INT8).strip().lower()
    if val in {"fp32", "float32", "raw", "off", "none", "disabled", "0"}:
        return T2S_PRECISION_FP32
    return T2S_PRECISION_INT8


def should_fold_vits_weight_norm() -> bool:
    return os.getenv("GENIE_FOLD_VITS_WEIGHT_NORM", "1").strip().lower() not in {"0", "false", "no", "off"}


def resolve_intra_threads(role: str) -> int:
    """Choose optimal ORT intra-op thread count for a given model role."""
    if role == "t2s_stage":
        stage_override = os.getenv("GENIE_ORT_T2S_STAGE_THREADS", "").strip()
        if stage_override.isdigit() and int(stage_override) > 0:
            return int(stage_override)

    global_override = os.getenv("GENIE_ORT_INTRA_THREADS", "").strip()
    if global_override.isdigit() and int(global_override) > 0:
        return int(global_override)

    physical = detect_physical_cores()
    if role == "t2s_stage":
        # Autoregressive single-token (batch=1, seq=1) decode suffers barrier overhead
        # above 4 threads; capping at min(physical, 4) yields optimal CPU throughput.
        return max(1, min(physical, 4))
    # Prefill (t2s_first), VITS convolutions, HuBERT, RoBERTa scale well up to physical cores (cap 8).
    return max(1, min(physical, 8))


def create_cpu_session_options(role: str = "default") -> ort.SessionOptions:
    """Create CPU-tuned ONNX Runtime SessionOptions for a specific model role."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.intra_op_num_threads = resolve_intra_threads(role)
    sess_options.inter_op_num_threads = 1
    sess_options.enable_cpu_mem_arena = should_use_cpu_mem_arena()
    sess_options.enable_mem_pattern = should_use_mem_pattern()
    sess_options.enable_mem_reuse = True

    # Avoid x86 denormal float stalls on near-silent audio regions
    sess_options.add_session_config_entry("session.set_denormal_as_zero", "1")

    if should_shrink_arena(role):
        sess_options.add_session_config_entry("session.memory.enable_memory_arena_shrinkage", "cpu:0")

    allow_spinning = os.getenv("GENIE_ORT_ALLOW_SPINNING", "").strip()
    if allow_spinning in {"0", "1"}:
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", allow_spinning)
    elif is_low_memory_mode():
        # Avoid busy-wait CPU spin on shared low-cost VPS vCPUs
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    return sess_options


def open_fp16_memmap(fp16_bin_path: str) -> np.ndarray:
    """Memory-map an FP16 weight file read-only without copying into RAM."""
    file_size = os.path.getsize(fp16_bin_path)
    if file_size == 0:
        return np.empty((0,), dtype=np.float16)
    return np.memmap(fp16_bin_path, dtype=np.float16, mode="r")


def _extract_external_slices(model_proto: onnx.ModelProto) -> Dict[str, Tuple[int, int]]:
    """Map external initializer name -> (fp16_elem_offset, elem_count) from FP32 byte offsets."""
    ext_slices: Dict[str, Tuple[int, int]] = {}
    for tensor in model_proto.graph.initializer:
        if tensor.data_location == TensorProto.EXTERNAL:
            offset = 0
            length = 0
            for entry in tensor.external_data:
                if entry.key == "offset":
                    offset = int(entry.value)
                elif entry.key == "length":
                    length = int(entry.value)
            ext_slices[tensor.name] = (offset // 4, length // 4)
    return ext_slices


def _read_tensor_fp32(
    tensor: onnx.TensorProto,
    ext_slices: Dict[str, Tuple[int, int]],
    fp16_arr: Optional[np.ndarray],
) -> np.ndarray:
    if tensor.name in ext_slices and fp16_arr is not None:
        start, count = ext_slices[tensor.name]
        if start + count <= len(fp16_arr):
            return fp16_arr[start : start + count].astype(np.float32).reshape(tuple(tensor.dims))
    return numpy_helper.to_array(tensor).astype(np.float32)


def _store_external_initializer(
    tensor: onnx.TensorProto,
    arr: np.ndarray,
    external_initializers: Dict[str, np.ndarray],
) -> None:
    """Mark a TensorProto as in-memory EXTERNAL so protobuf never duplicates large weight bytes."""
    contig = np.ascontiguousarray(arr)
    tensor.data_type = helper.np_dtype_to_tensor_dtype(contig.dtype)
    del tensor.dims[:]
    tensor.dims.extend(int(d) for d in contig.shape)
    tensor.ClearField("raw_data")
    tensor.ClearField("float_data")
    tensor.ClearField("int32_data")
    tensor.ClearField("int64_data")
    tensor.ClearField("double_data")
    tensor.ClearField("uint64_data")
    del tensor.external_data[:]
    for k, v in (("location", "in_memory"), ("offset", "0"), ("length", str(contig.nbytes))):
        entry = tensor.external_data.add()
        entry.key = k
        entry.value = v
    tensor.data_location = TensorProto.EXTERNAL
    external_initializers[tensor.name] = contig


def _make_initializer_proto(
    arr: np.ndarray,
    name: str,
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
) -> onnx.TensorProto:
    if external_initializers is not None and arr.nbytes >= _EXTERNAL_INIT_MIN_BYTES:
        tensor = onnx.TensorProto()
        tensor.name = name
        _store_external_initializer(tensor, arr, external_initializers)
        return tensor
    return numpy_helper.from_array(arr, name=name)


def _materialize_remaining_external_data(
    model_proto: onnx.ModelProto,
    ext_slices: Dict[str, Tuple[int, int]],
    fp16_arr: Optional[np.ndarray],
    removed_inits: set[str],
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """Materialize only surviving initializers directly from FP16 memmap (zero-copy via external_initializers when given)."""
    kept: List[onnx.TensorProto] = []
    n_elems = len(fp16_arr) if fp16_arr is not None else 0

    for tensor in model_proto.graph.initializer:
        if tensor.name in removed_inits:
            continue
        if tensor.name in ext_slices and fp16_arr is not None:
            start, count = ext_slices[tensor.name]
            if start + count > n_elems:
                logger.warning(
                    "Tensor %s requested data range exceeding FP16 bin file (%d + %d > %d).",
                    tensor.name,
                    start,
                    count,
                    n_elems,
                )
                kept.append(tensor)
                continue
            arr = fp16_arr[start : start + count].astype(np.float32)
            if tensor.dims:
                arr = arr.reshape(tuple(tensor.dims))
            if external_initializers is not None and arr.nbytes >= _EXTERNAL_INIT_MIN_BYTES:
                _store_external_initializer(tensor, arr, external_initializers)
            else:
                tensor.raw_data = arr.tobytes()
                del tensor.external_data[:]
                tensor.data_location = TensorProto.DEFAULT
        elif external_initializers is not None and tensor.data_location != TensorProto.EXTERNAL:
            raw_len = len(tensor.raw_data)
            if raw_len >= _EXTERNAL_INIT_MIN_BYTES:
                arr = numpy_helper.to_array(tensor)
                _store_external_initializer(tensor, arr, external_initializers)
        kept.append(tensor)

    del model_proto.graph.initializer[:]
    model_proto.graph.initializer.extend(kept)


def inject_fp16_external_data_memmap(
    model_proto: onnx.ModelProto,
    fp16_arr: np.ndarray,
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
) -> onnx.ModelProto:
    """Patch all external initializers slice-by-slice from an FP16 memmap."""
    ext_slices = _extract_external_slices(model_proto)
    _materialize_remaining_external_data(
        model_proto,
        ext_slices,
        fp16_arr,
        set(),
        external_initializers=external_initializers,
    )
    return model_proto


def create_session_from_proto(
    model_proto: onnx.ModelProto,
    providers: List[str],
    sess_options: ort.SessionOptions,
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
    shared_ort_values: Optional[Dict[str, ort.OrtValue]] = None,
) -> ort.InferenceSession:
    """Build an ORT InferenceSession using add_external_initializers to avoid multi-hundred-MB protobuf serialization spikes."""
    if external_initializers and hasattr(sess_options, "add_external_initializers"):
        ext_names: List[str] = []
        ext_vals: List[ort.OrtValue] = []
        for name, arr in external_initializers.items():
            if shared_ort_values is not None and name in shared_ort_values:
                ov = shared_ort_values[name]
            else:
                ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr))
                if shared_ort_values is not None:
                    shared_ort_values[name] = ov
            ext_names.append(name)
            ext_vals.append(ov)
        sess_options.add_external_initializers(ext_names, ext_vals)
        serialized = model_proto.SerializeToString()
        del model_proto
        session = ort.InferenceSession(serialized, providers=providers, sess_options=sess_options)
        del serialized, ext_names, ext_vals
        return session

    serialized = model_proto.SerializeToString()
    del model_proto
    session = ort.InferenceSession(serialized, providers=providers, sess_options=sess_options)
    del serialized
    return session


def _ensure_ms_opset(model_proto: onnx.ModelProto) -> None:
    if not any(op.domain == "com.microsoft" for op in model_proto.opset_import):
        ms_op = model_proto.opset_import.add()
        ms_op.domain = "com.microsoft"
        ms_op.version = 1


def optimize_t2s_decoder_proto(
    model_proto: onnx.ModelProto,
    fp16_arr: Optional[np.ndarray],
    is_stage: bool,
    precision: Optional[str] = None,
    shared_weight_cache: Optional[Dict[str, Tuple[np.ndarray, ...]]] = None,
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[onnx.ModelProto, int]:
    """Optimize a GPT-SoVITS T2S decoder ONNX graph in-memory for CPU inference.

    Returns (optimized_model_proto, num_fused_layers).
    If the graph does not match standard Genie T2S Transformer structure, unmatched
    nodes are preserved untouched.
    """
    mode = precision or get_t2s_precision()
    ext_slices = _extract_external_slices(model_proto)

    if mode == T2S_PRECISION_RAW:
        _materialize_remaining_external_data(
            model_proto,
            ext_slices,
            fp16_arr,
            set(),
            external_initializers=external_initializers,
        )
        return model_proto, 0

    quantize_int8 = mode == T2S_PRECISION_INT8
    init_by_name = {t.name: t for t in model_proto.graph.initializer}
    nodes = list(model_proto.graph.node)
    n_total = len(nodes)

    new_nodes: List[onnx.NodeProto] = []
    new_inits: List[onnx.TensorProto] = []
    removed_inits: set[str] = set()

    split_512_name = "opt_split_512"
    reshape_1td_name = "opt_shape_1_neg1_512"
    reshape_t1d_name = "opt_shape_neg1_1_512"
    mask_unsq_axes_name = "opt_mask_unsq_axes"
    mask_4d_name = "opt_mask_4d"

    used_split_512 = False
    used_reshape_1td = False
    used_reshape_t1d = False
    used_mask_4d = False
    used_ms_domain = False

    q_idx = 0

    def make_linear(x_in: str, weight_name: str, bias_name: Optional[str], y_out: str) -> List[onnx.NodeProto]:
        nonlocal q_idx, used_ms_domain
        p = f"opt_lin_{q_idx}"
        q_idx += 1
        removed_inits.add(weight_name)

        cache_key = f"{mode}:{weight_name}"
        cached = shared_weight_cache.get(cache_key) if shared_weight_cache is not None else None

        if quantize_int8:
            used_ms_domain = True
            if cached is not None:
                w_q, w_scale = cached
            else:
                w_nk = _read_tensor_fp32(init_by_name[weight_name], ext_slices, fp16_arr)
                w_kn = np.ascontiguousarray(w_nk.T)
                max_abs = np.max(np.abs(w_kn), axis=0)
                w_scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
                w_q = np.ascontiguousarray(np.clip(np.round(w_kn / w_scale[None, :]), -127, 127).astype(np.int8))
                if shared_weight_cache is not None:
                    shared_weight_cache[cache_key] = (w_q, w_scale)
            wq_name, ws_name = f"{p}_wq", f"{p}_ws"
            new_inits.append(_make_initializer_proto(w_q, wq_name, external_initializers))
            new_inits.append(_make_initializer_proto(w_scale, ws_name, external_initializers))
            dq_inputs = [x_in, wq_name, ws_name, ""]
            if bias_name:
                dq_inputs.append(bias_name)
            return [helper.make_node("DynamicQuantizeMatMul", dq_inputs, [y_out], domain="com.microsoft")]

        # Pure FP32 with pre-transposed weight
        if cached is not None:
            (w_kn,) = cached
        else:
            w_nk = _read_tensor_fp32(init_by_name[weight_name], ext_slices, fp16_arr)
            w_kn = np.ascontiguousarray(w_nk.T)
            if shared_weight_cache is not None:
                shared_weight_cache[cache_key] = (w_kn,)
        w_name = f"{p}_wkn"
        new_inits.append(_make_initializer_proto(w_kn, w_name, external_initializers))
        if bias_name:
            mm_out = f"{p}_mm"
            return [
                helper.make_node("MatMul", [x_in, w_name], [mm_out]),
                helper.make_node("Add", [mm_out, bias_name], [y_out]),
            ]
        return [helper.make_node("MatMul", [x_in, w_name], [y_out])]

    def _has_layer_weights(lp_full: str) -> bool:
        required = (
            f"{lp_full}.self_attn.in_proj_weight",
            f"{lp_full}.self_attn.in_proj_bias",
            f"{lp_full}.self_attn.out_proj.weight",
            f"{lp_full}.self_attn.out_proj.bias",
            f"{lp_full}.norm1.weight",
            f"{lp_full}.norm1.bias",
            f"{lp_full}.linear1.weight",
            f"{lp_full}.linear1.bias",
            f"{lp_full}.linear2.weight",
            f"{lp_full}.linear2.bias",
            f"{lp_full}.norm2.weight",
            f"{lp_full}.norm2.bias",
        )
        return all(k in init_by_name for k in required)

    fused_layers = 0
    i = 0
    while i < n_total:
        node = nodes[i]

        # Pattern A: t2s_stage_decoder Transformer layer
        if (
            is_stage
            and node.op_type == "Transpose"
            and len(node.input) == 1
            and node.input[0].startswith("transformer_encoder.layers.")
            and node.input[0].endswith(".self_attn.in_proj_weight")
            and i + 1 < n_total
            and nodes[i + 1].op_type == "MatMul"
        ):
            lp_full = node.input[0][: -len(".self_attn.in_proj_weight")]
            lnum = lp_full.split(".")[-1]
            end_i = next(
                (
                    j
                    for j in range(i, min(i + 95, n_total))
                    if nodes[j].op_type == "LayerNormalization" and f"{lp_full}.norm2.weight" in nodes[j].input
                ),
                None,
            )
            norm1_node = (
                next(
                    (
                        nodes[k]
                        for k in range(i, end_i)
                        if nodes[k].op_type == "LayerNormalization" and f"{lp_full}.norm1.weight" in nodes[k].input
                    ),
                    None,
                )
                if end_i is not None
                else None
            )
            if end_i is not None and norm1_node is not None and _has_layer_weights(lp_full):
                x_in = nodes[i + 1].input[0]
                y_out = nodes[end_i].output[0]
                eps1 = next((a.f for a in norm1_node.attribute if a.name == "epsilon"), 1e-5)
                eps2 = next((a.f for a in nodes[end_i].attribute if a.name == "epsilon"), 1e-5)
                lp = f"opt_l{lnum}"

                used_split_512 = True
                used_reshape_1td = True
                used_ms_domain = True

                new_nodes.extend(
                    make_linear(x_in, f"{lp_full}.self_attn.in_proj_weight", f"{lp_full}.self_attn.in_proj_bias", f"{lp}_qkv")
                )
                new_nodes.append(
                    helper.make_node("Split", [f"{lp}_qkv", split_512_name], [f"{lp}_q", f"{lp}_k", f"{lp}_v"], axis=2)
                )
                new_nodes.append(
                    helper.make_node("Concat", [f"past_k_layer_{lnum}", f"{lp}_k"], [f"present_k_layer_{lnum}"], axis=0)
                )
                new_nodes.append(
                    helper.make_node("Concat", [f"past_v_layer_{lnum}", f"{lp}_v"], [f"present_v_layer_{lnum}"], axis=0)
                )
                new_nodes.append(helper.make_node("Reshape", [f"present_k_layer_{lnum}", reshape_1td_name], [f"{lp}_kb"]))
                new_nodes.append(helper.make_node("Reshape", [f"present_v_layer_{lnum}", reshape_1td_name], [f"{lp}_vb"]))
                new_nodes.append(
                    helper.make_node(
                        "MultiHeadAttention",
                        [f"{lp}_q", f"{lp}_kb", f"{lp}_vb"],
                        [f"{lp}_mha"],
                        domain="com.microsoft",
                        num_heads=16,
                    )
                )
                new_nodes.extend(
                    make_linear(
                        f"{lp}_mha",
                        f"{lp_full}.self_attn.out_proj.weight",
                        f"{lp_full}.self_attn.out_proj.bias",
                        f"{lp}_outp",
                    )
                )
                new_nodes.append(
                    helper.make_node(
                        "SkipLayerNormalization",
                        [x_in, f"{lp}_outp", f"{lp_full}.norm1.weight", f"{lp_full}.norm1.bias"],
                        [f"{lp}_n1"],
                        domain="com.microsoft",
                        epsilon=eps1,
                    )
                )
                new_nodes.extend(
                    make_linear(f"{lp}_n1", f"{lp_full}.linear1.weight", f"{lp_full}.linear1.bias", f"{lp}_ff1")
                )
                new_nodes.append(helper.make_node("Relu", [f"{lp}_ff1"], [f"{lp}_relu"]))
                new_nodes.extend(
                    make_linear(f"{lp}_relu", f"{lp_full}.linear2.weight", f"{lp_full}.linear2.bias", f"{lp}_ff2")
                )
                new_nodes.append(
                    helper.make_node(
                        "SkipLayerNormalization",
                        [f"{lp}_n1", f"{lp}_ff2", f"{lp_full}.norm2.weight", f"{lp_full}.norm2.bias"],
                        [y_out],
                        domain="com.microsoft",
                        epsilon=eps2,
                    )
                )
                fused_layers += 1
                i = end_i + 1
                continue

        # Pattern B: t2s_first_stage_decoder Transformer layer (with causal attention bias)
        if (
            not is_stage
            and node.op_type == "Transpose"
            and i + 2 < n_total
            and nodes[i + 1].op_type == "Transpose"
            and len(nodes[i + 1].input) == 1
            and nodes[i + 1].input[0].startswith("transformer_encoder.layers.")
            and nodes[i + 1].input[0].endswith(".self_attn.in_proj_weight")
        ):
            lp_full = nodes[i + 1].input[0][: -len(".self_attn.in_proj_weight")]
            lnum = lp_full.split(".")[-1]
            end_i = next(
                (
                    j
                    for j in range(i, min(i + 100, n_total))
                    if nodes[j].op_type == "LayerNormalization" and f"{lp_full}.norm2.weight" in nodes[j].input
                ),
                None,
            )
            norm1_node = (
                next(
                    (
                        nodes[k]
                        for k in range(i, end_i)
                        if nodes[k].op_type == "LayerNormalization" and f"{lp_full}.norm1.weight" in nodes[k].input
                    ),
                    None,
                )
                if end_i is not None
                else None
            )
            # Find the causal mask tensor added before Softmax inside this layer
            mask_src: Optional[str] = None
            if end_i is not None:
                for k in range(i, end_i):
                    if nodes[k].op_type == "Softmax":
                        add_before = next(
                            (nodes[m] for m in range(k - 1, i, -1) if nodes[m].op_type == "Add" and nodes[m].output[0] == nodes[k].input[0]),
                            None,
                        )
                        if add_before is not None and len(add_before.input) == 2:
                            mask_src = add_before.input[1]
                        break

            if end_i is not None and norm1_node is not None and mask_src is not None and _has_layer_weights(lp_full):
                if not used_mask_4d:
                    new_nodes.append(helper.make_node("Unsqueeze", [mask_src, mask_unsq_axes_name], [mask_4d_name]))
                    used_mask_4d = True

                x_in = node.input[0]  # [1, T, 512]
                y_out = nodes[end_i].output[0]
                eps1 = next((a.f for a in norm1_node.attribute if a.name == "epsilon"), 1e-5)
                eps2 = next((a.f for a in nodes[end_i].attribute if a.name == "epsilon"), 1e-5)
                lp = f"opt_l{lnum}"

                used_split_512 = True
                used_reshape_t1d = True
                used_ms_domain = True

                new_nodes.extend(
                    make_linear(x_in, f"{lp_full}.self_attn.in_proj_weight", f"{lp_full}.self_attn.in_proj_bias", f"{lp}_qkv")
                )
                new_nodes.append(
                    helper.make_node("Split", [f"{lp}_qkv", split_512_name], [f"{lp}_q", f"{lp}_k", f"{lp}_v"], axis=2)
                )
                # Zero-copy view [1, T, 512] -> [T, 1, 512] for KV cache handoff to stage_decoder
                new_nodes.append(helper.make_node("Reshape", [f"{lp}_k", reshape_t1d_name], [f"present_k_layer_{lnum}"]))
                new_nodes.append(helper.make_node("Reshape", [f"{lp}_v", reshape_t1d_name], [f"present_v_layer_{lnum}"]))
                new_nodes.append(
                    helper.make_node(
                        "MultiHeadAttention",
                        [f"{lp}_q", f"{lp}_k", f"{lp}_v", "", "", mask_4d_name],
                        [f"{lp}_mha"],
                        domain="com.microsoft",
                        num_heads=16,
                    )
                )
                new_nodes.extend(
                    make_linear(
                        f"{lp}_mha",
                        f"{lp_full}.self_attn.out_proj.weight",
                        f"{lp_full}.self_attn.out_proj.bias",
                        f"{lp}_outp",
                    )
                )
                new_nodes.append(
                    helper.make_node(
                        "SkipLayerNormalization",
                        [x_in, f"{lp}_outp", f"{lp_full}.norm1.weight", f"{lp_full}.norm1.bias"],
                        [f"{lp}_n1"],
                        domain="com.microsoft",
                        epsilon=eps1,
                    )
                )
                new_nodes.extend(
                    make_linear(f"{lp}_n1", f"{lp_full}.linear1.weight", f"{lp_full}.linear1.bias", f"{lp}_ff1")
                )
                new_nodes.append(helper.make_node("Relu", [f"{lp}_ff1"], [f"{lp}_relu"]))
                new_nodes.extend(
                    make_linear(f"{lp}_relu", f"{lp_full}.linear2.weight", f"{lp_full}.linear2.bias", f"{lp}_ff2")
                )
                new_nodes.append(
                    helper.make_node(
                        "SkipLayerNormalization",
                        [f"{lp}_n1", f"{lp}_ff2", f"{lp_full}.norm2.weight", f"{lp_full}.norm2.bias"],
                        [y_out],
                        domain="com.microsoft",
                        epsilon=eps2,
                    )
                )
                fused_layers += 1
                i = end_i + 1
                continue

        # Pattern C: Final ar_predict_layer Transpose + MatMul
        if (
            node.op_type == "Transpose"
            and i + 1 < n_total
            and nodes[i + 1].op_type == "MatMul"
            and len(node.input) == 1
            and node.input[0] == "ar_predict_layer.weight"
            and node.input[0] in init_by_name
            and nodes[i + 1].input[1] == node.output[0]
        ):
            mm = nodes[i + 1]
            new_nodes.extend(make_linear(mm.input[0], "ar_predict_layer.weight", None, mm.output[0]))
            i += 2
            continue

        new_nodes.append(node)
        i += 1

    if used_ms_domain:
        _ensure_ms_opset(model_proto)
    if used_split_512:
        new_inits.append(numpy_helper.from_array(np.array([512, 512, 512], dtype=np.int64), name=split_512_name))
    if used_reshape_1td:
        new_inits.append(numpy_helper.from_array(np.array([1, -1, 512], dtype=np.int64), name=reshape_1td_name))
    if used_reshape_t1d:
        new_inits.append(numpy_helper.from_array(np.array([-1, 1, 512], dtype=np.int64), name=reshape_t1d_name))
    if used_mask_4d:
        new_inits.append(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name=mask_unsq_axes_name))

    _materialize_remaining_external_data(
        model_proto,
        ext_slices,
        fp16_arr,
        removed_inits,
        external_initializers=external_initializers,
    )
    del model_proto.graph.node[:]
    model_proto.graph.node.extend(new_nodes)
    model_proto.graph.initializer.extend(new_inits)

    return model_proto, fused_layers


def fold_vits_weight_norm_proto(
    model_proto: onnx.ModelProto,
    fp16_arr: Optional[np.ndarray],
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[onnx.ModelProto, int]:
    """Losslessly pre-fold PyTorch weight_norm (`ReduceL2 -> Div -> Mul`) in VITS at load time."""
    ext_slices = _extract_external_slices(model_proto)
    if not should_fold_vits_weight_norm():
        _materialize_remaining_external_data(
            model_proto,
            ext_slices,
            fp16_arr,
            set(),
            external_initializers=external_initializers,
        )
        return model_proto, 0

    init_by_name = {t.name: t for t in model_proto.graph.initializer}
    const_node_by_out: Dict[str, Tuple[onnx.NodeProto, np.ndarray]] = {}
    prod_by_out: Dict[str, onnx.NodeProto] = {}
    consumer_count: Dict[str, int] = {}

    for node in model_proto.graph.node:
        for out in node.output:
            prod_by_out[out] = node
        for inp in node.input:
            consumer_count[inp] = consumer_count.get(inp, 0) + 1
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    const_node_by_out[node.output[0]] = (node, numpy_helper.to_array(attr.t))
                    break

    removed_node_ids: set[int] = set()
    removed_inits: set[str] = set()
    new_inits: List[onnx.TensorProto] = []
    folded_count = 0

    for node in model_proto.graph.node:
        if node.op_type != "Mul" or len(node.input) != 2:
            continue
        a, b = node.input
        if b in init_by_name and a in prod_by_out and prod_by_out[a].op_type == "Div":
            div_node, wg_name = prod_by_out[a], b
        elif a in init_by_name and b in prod_by_out and prod_by_out[b].op_type == "Div":
            div_node, wg_name = prod_by_out[b], a
        else:
            continue

        if len(div_node.input) != 2:
            continue
        wv_name, rl2_out = div_node.input[0], div_node.input[1]
        if wv_name not in init_by_name or rl2_out not in prod_by_out:
            continue
        rl2_node = prod_by_out[rl2_out]
        if rl2_node.op_type != "ReduceL2" or not rl2_node.input or rl2_node.input[0] != wv_name:
            continue

        # Only fold if weight_v, weight_g, and intermediate Div/ReduceL2 are exclusive to this pattern
        if consumer_count.get(div_node.output[0], 0) != 1 or consumer_count.get(rl2_out, 0) != 1:
            continue

        axes_const_node: Optional[onnx.NodeProto] = None
        if len(rl2_node.input) > 1 and rl2_node.input[1] in const_node_by_out:
            axes_const_node, axes_arr = const_node_by_out[rl2_node.input[1]]
            axes = tuple(int(x) for x in axes_arr.ravel())
        else:
            axes = tuple(next((a_attr.ints for a_attr in rl2_node.attribute if a_attr.name == "axes"), ()))
        keepdims = next((bool(attr.i) for attr in rl2_node.attribute if attr.name == "keepdims"), True)

        wv = _read_tensor_fp32(init_by_name[wv_name], ext_slices, fp16_arr)
        wg = _read_tensor_fp32(init_by_name[wg_name], ext_slices, fp16_arr)
        norm = np.sqrt(np.sum(wv * wv, axis=axes, keepdims=keepdims))
        w_fused = np.ascontiguousarray((wv / norm) * wg, dtype=np.float32)

        new_inits.append(_make_initializer_proto(w_fused, node.output[0], external_initializers))
        removed_node_ids.update((id(node), id(div_node), id(rl2_node)))
        if axes_const_node is not None and consumer_count.get(axes_const_node.output[0], 0) == 1:
            removed_node_ids.add(id(axes_const_node))
        if consumer_count.get(wv_name, 0) == 2:  # Div + ReduceL2
            removed_inits.add(wv_name)
        if consumer_count.get(wg_name, 0) == 1:
            removed_inits.add(wg_name)
        folded_count += 1

    if folded_count > 0:
        kept_nodes = [n for n in model_proto.graph.node if id(n) not in removed_node_ids]
        del model_proto.graph.node[:]
        model_proto.graph.node.extend(kept_nodes)

    _materialize_remaining_external_data(
        model_proto,
        ext_slices,
        fp16_arr,
        removed_inits,
        external_initializers=external_initializers,
    )
    if new_inits:
        model_proto.graph.initializer.extend(new_inits)

    return model_proto, folded_count


def optimize_generic_linear_int8_proto(
    model_proto: onnx.ModelProto,
    fp16_arr: Optional[np.ndarray] = None,
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
    min_elements: int = 65536,
) -> Tuple[onnx.ModelProto, int]:
    """Dynamically quantize large constant 2D MatMul / Gemm weights to per-column symmetric INT8.

    Targets auxiliary Transformer encoders (e.g. Chinese RoBERTa, CN-HuBERT) to reduce RAM by ~3.5-4x
    while preserving float32 input/output interfaces via `com.microsoft.DynamicQuantizeMatMul`.
    """
    ext_slices = _extract_external_slices(model_proto)
    init_by_name = {t.name: t for t in model_proto.graph.initializer}

    consumer_count: Dict[str, int] = {}
    for node in model_proto.graph.node:
        for inp in node.input:
            if inp:
                consumer_count[inp] = consumer_count.get(inp, 0) + 1

    nodes = list(model_proto.graph.node)
    new_nodes: List[onnx.NodeProto] = []
    new_inits: List[onnx.TensorProto] = []
    removed_inits: set[str] = set()
    quantized_weights: Dict[str, Tuple[str, str]] = {}
    weight_use_converted: Dict[str, int] = {}
    q_idx = 0
    quantized_ops = 0

    def _quantize_2d(weight_name: str, transpose: bool) -> Tuple[str, str]:
        nonlocal q_idx
        key = f"{weight_name}:T={int(transpose)}"
        if key in quantized_weights:
            return quantized_weights[key]
        w = _read_tensor_fp32(init_by_name[weight_name], ext_slices, fp16_arr)
        w_kn = np.ascontiguousarray(w.T if transpose else w)
        max_abs = np.max(np.abs(w_kn), axis=0)
        w_scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
        w_q = np.ascontiguousarray(np.clip(np.round(w_kn / w_scale[None, :]), -127, 127).astype(np.int8))
        wq_name = f"opt_aux_{q_idx}_wq"
        ws_name = f"opt_aux_{q_idx}_ws"
        q_idx += 1
        new_inits.append(_make_initializer_proto(w_q, wq_name, external_initializers))
        new_inits.append(_make_initializer_proto(w_scale, ws_name, external_initializers))
        quantized_weights[key] = (wq_name, ws_name)
        return wq_name, ws_name

    def _is_eligible_weight(name: str) -> bool:
        t = init_by_name.get(name)
        if t is None or len(t.dims) != 2:
            return False
        if t.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
            return False
        return int(t.dims[0]) * int(t.dims[1]) >= min_elements

    def _is_1d_fp32_bias(name: str, out_dim: int) -> bool:
        t = init_by_name.get(name)
        return (
            t is not None
            and len(t.dims) == 1
            and int(t.dims[0]) == out_dim
            and t.data_type == TensorProto.FLOAT
        )

    i = 0
    n_total = len(nodes)
    while i < n_total:
        node = nodes[i]
        # Pattern 1: MatMul(A, B_const_2d) [+ optional Add(mm_out, bias_1d)]
        if (
            node.op_type == "MatMul"
            and len(node.input) == 2
            and _is_eligible_weight(node.input[1])
            and init_by_name[node.input[1]].data_type == TensorProto.FLOAT
        ):
            w_name = node.input[1]
            out_dim = int(init_by_name[w_name].dims[1])
            wq_name, ws_name = _quantize_2d(w_name, transpose=False)
            weight_use_converted[w_name] = weight_use_converted.get(w_name, 0) + 1

            bias_name: Optional[str] = None
            out_name = node.output[0]
            if (
                i + 1 < n_total
                and nodes[i + 1].op_type == "Add"
                and consumer_count.get(out_name, 0) == 1
                and len(nodes[i + 1].input) == 2
            ):
                nxt = nodes[i + 1]
                if nxt.input[0] == out_name and _is_1d_fp32_bias(nxt.input[1], out_dim):
                    bias_name = nxt.input[1]
                    out_name = nxt.output[0]
                    i += 1
                elif nxt.input[1] == out_name and _is_1d_fp32_bias(nxt.input[0], out_dim):
                    bias_name = nxt.input[0]
                    out_name = nxt.output[0]
                    i += 1

            dq_inputs = [node.input[0], wq_name, ws_name, ""]
            if bias_name is not None:
                dq_inputs.append(bias_name)
            new_nodes.append(
                helper.make_node("DynamicQuantizeMatMul", dq_inputs, [out_name], domain="com.microsoft")
            )
            quantized_ops += 1
            i += 1
            continue

        # Pattern 2: Gemm(A, B_const_2d, [C_bias]) with alpha==1, beta==1, transA==0
        if (
            node.op_type == "Gemm"
            and len(node.input) in (2, 3)
            and _is_eligible_weight(node.input[1])
            and init_by_name[node.input[1]].data_type == TensorProto.FLOAT
        ):
            alpha = next((a.f for a in node.attribute if a.name == "alpha"), 1.0)
            beta = next((a.f for a in node.attribute if a.name == "beta"), 1.0)
            trans_a = next((a.i for a in node.attribute if a.name == "transA"), 0)
            trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
            w_name = node.input[1]
            out_dim = int(init_by_name[w_name].dims[0] if trans_b else init_by_name[w_name].dims[1])
            bias_ok = len(node.input) == 2 or _is_1d_fp32_bias(node.input[2], out_dim)
            if abs(alpha - 1.0) < 1e-6 and abs(beta - 1.0) < 1e-6 and trans_a == 0 and bias_ok:
                wq_name, ws_name = _quantize_2d(w_name, transpose=bool(trans_b))
                weight_use_converted[w_name] = weight_use_converted.get(w_name, 0) + 1
                dq_inputs = [node.input[0], wq_name, ws_name, ""]
                if len(node.input) == 3:
                    dq_inputs.append(node.input[2])
                new_nodes.append(
                    helper.make_node(
                        "DynamicQuantizeMatMul",
                        dq_inputs,
                        [node.output[0]],
                        domain="com.microsoft",
                    )
                )
                quantized_ops += 1
                i += 1
                continue

        new_nodes.append(node)
        i += 1

    for w_name, conv_cnt in weight_use_converted.items():
        if conv_cnt >= consumer_count.get(w_name, 0):
            removed_inits.add(w_name)

    if quantized_ops > 0:
        _ensure_ms_opset(model_proto)
        del model_proto.graph.node[:]
        model_proto.graph.node.extend(new_nodes)

    _materialize_remaining_external_data(
        model_proto,
        ext_slices,
        fp16_arr,
        removed_inits,
        external_initializers=external_initializers,
    )
    if new_inits:
        model_proto.graph.initializer.extend(new_inits)

    return model_proto, quantized_ops


def optimize_cfm_dit_proto(
    model_proto: onnx.ModelProto,
    fp16_arr: Optional[np.ndarray],
    precision: Optional[str] = None,
    external_initializers: Optional[Dict[str, np.ndarray]] = None,
    min_elements: int = 4096,
) -> Tuple[onnx.ModelProto, int]:
    """Optimize a GPT-SoVITS V4/V5 CFM DiT ONNX graph for CPU via per-column INT8 DynamicQuantizeMatMul."""
    mode = precision or get_cfm_precision()
    if mode == T2S_PRECISION_INT8:
        return optimize_generic_linear_int8_proto(
            model_proto,
            fp16_arr=fp16_arr,
            external_initializers=external_initializers,
            min_elements=min_elements,
        )
    ext_slices = _extract_external_slices(model_proto)
    _materialize_remaining_external_data(
        model_proto,
        ext_slices,
        fp16_arr,
        set(),
        external_initializers=external_initializers,
    )
    return model_proto, 0
