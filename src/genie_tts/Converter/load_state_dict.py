"""Zero-PyTorch lazy checkpoint loader (.pth / .ckpt / .safetensors) and architecture inspector.

Supports:
- Standard PyTorch ZIP checkpoints (PyTorch >= 1.6) with or without GPT-SoVITS 2-byte magic headers
  (``b'00'`` v2, ``b'03'`` v3, ``b'04'`` v4, ``b'05'`` v2Pro, ``b'06'`` v2ProPlus).
- Pure-Python lazy ``.safetensors`` checkpoints (no external ``safetensors`` dependency required).
- Optional ``torch.load`` fallback for legacy pre-1.6 non-ZIP pickle/tar checkpoints when ``torch`` is installed.
- Automatic key normalization across exported inference weights, PyTorch Lightning ``state_dict`` checkpoints,
  raw SoVITS ``G_*.pth`` training checkpoints (``model`` key), DDP ``module.`` prefixes, and PyTorch 2.1+
  ``parametrizations.weight.original0/1`` weight_norm naming.
"""

from __future__ import annotations

import codecs
from collections import OrderedDict
import contextlib
import functools
import io
import json
import logging
import math
import os
import pickle
import struct
import sys
import types
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import utils as _converter_utils

logger = logging.getLogger(__name__)

SOVITS_HEADER_MAP: Dict[bytes, str] = {
    b"00": "v2",
    b"03": "v3",
    b"04": "v4",
    b"05": "v2Pro",
    b"06": "v2ProPlus",
}

_TORCH_STORAGE_DTYPE_MAP: Dict[str, str] = {
    "FloatStorage": "float32",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "DoubleStorage": "float64",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
    "UntypedStorage": "uint8",
}

_SAFETENSORS_DTYPE_MAP: Dict[str, str] = {
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "F64": "float64",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}

_DTYPE_TO_NUMPY: Dict[str, Any] = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": np.uint16,  # converted via exact IEEE-754 shift when cast to float
    "float64": np.float64,
    "int64": np.int64,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
    "uint8": np.uint8,
    "bool": np.bool_,
}


def _bfloat16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Losslessly convert IEEE-754 bfloat16 (stored as uint16) to float32."""
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _is_c_contiguous_stride(shape: Tuple[int, ...], stride: Tuple[int, ...]) -> bool:
    if len(shape) != len(stride):
        return False
    expected = 1
    for dim, st in zip(reversed(shape), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= max(dim, 1)
    return True


def _decode_buffer_to_ndarray(
    raw: bytes,
    *,
    dtype_name: str,
    shape: Tuple[int, ...],
    storage_offset: int = 0,
    stride: Optional[Tuple[int, ...]] = None,
    byteorder: str = "little",
) -> np.ndarray:
    np_base = np.dtype(_DTYPE_TO_NUMPY[dtype_name])
    if byteorder == "big" and np_base.itemsize > 1:
        np_dtype = np_base.newbyteorder(">")
    else:
        np_dtype = np_base.newbyteorder("<")

    flat = np.frombuffer(raw, dtype=np_dtype)
    if not shape:
        arr = flat[storage_offset : storage_offset + 1].reshape(())
    else:
        numel = math.prod(shape)
        if numel == 0:
            arr = np.empty(shape, dtype=np_dtype)
        elif stride is None or _is_c_contiguous_stride(shape, stride):
            arr = flat[storage_offset : storage_offset + numel].reshape(shape)
        else:
            byte_strides = tuple(int(s) * np_dtype.itemsize for s in stride)
            arr = np.lib.stride_tricks.as_strided(
                flat[storage_offset:],
                shape=shape,
                strides=byte_strides,
            ).copy()

    if dtype_name == "bfloat16":
        return _bfloat16_u16_to_float32(arr.astype(np.uint16, copy=False))
    return np.ascontiguousarray(arr)


class _PatchedHeaderFile(io.RawIOBase):
    """Seekable binary file wrapper patching bytes 0..1 to b'PK' without copying the file into RAM."""

    def __init__(self, path: str, patch_pk: bool) -> None:
        self._fh = open(path, "rb")
        self._patch_pk = patch_pk
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._pos = self._fh.seek(offset, whence)
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:
        start = self._pos
        n = self._fh.readinto(b)
        if not n:
            return 0
        self._pos = start + n
        if self._patch_pk and start < 2:
            mv = memoryview(b).cast("B")
            if start == 0:
                mv[0] = ord("P")
                if n > 1:
                    mv[1] = ord("K")
            elif start == 1:
                mv[0] = ord("K")
        return n

    def read(self, size: int = -1) -> bytes:
        start = self._pos
        data = self._fh.read(size)
        if not data:
            return data
        self._pos = start + len(data)
        if self._patch_pk and start < 2:
            buf = bytearray(data)
            if start == 0:
                buf[0] = ord("P")
                if len(buf) > 1:
                    buf[1] = ord("K")
            elif start == 1:
                buf[0] = ord("K")
            return bytes(buf)
        return data

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
            super().close()


class _StorageTypeMarker:
    def __init__(self, dtype_name: str) -> None:
        self.dtype_name = dtype_name


@dataclass
class _LazyZipStorage:
    zip_file: zipfile.ZipFile
    member_path: str
    dtype_name: str
    numel: int
    byteorder: str = "little"

    def read_bytes(self) -> bytes:
        return self.zip_file.read(self.member_path)


class LazyTensor:
    """Lightweight lazy tensor descriptor backed by a ZIP entry, safetensors slice, ndarray, or torch.Tensor."""

    def __init__(
        self,
        *,
        shape: Tuple[int, ...],
        dtype_name: str,
        zip_storage: Optional[_LazyZipStorage] = None,
        storage_offset: int = 0,
        stride: Optional[Tuple[int, ...]] = None,
        safetensors_path: Optional[str] = None,
        safetensors_offset: int = 0,
        safetensors_length: int = 0,
        array: Optional[np.ndarray] = None,
        torch_tensor: Any = None,
    ) -> None:
        self.shape: Tuple[int, ...] = tuple(int(d) for d in shape)
        self.dtype_name: str = dtype_name
        self._zip_storage = zip_storage
        self._storage_offset = int(storage_offset)
        self._stride = tuple(int(s) for s in stride) if stride is not None else None
        self._safetensors_path = safetensors_path
        self._safetensors_offset = int(safetensors_offset)
        self._safetensors_length = int(safetensors_length)
        self._array = array
        self._torch_tensor = torch_tensor

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def to_numpy(self, dtype: Any = None) -> np.ndarray:
        if self._torch_tensor is not None:
            t = self._torch_tensor
            if dtype is not None:
                import torch  # only reached when wrapped from a real torch.Tensor

                if dtype == np.float16:
                    arr = t.detach().to(torch.float16).cpu().numpy()
                elif dtype == np.float32:
                    arr = t.detach().to(torch.float32).cpu().numpy()
                else:
                    arr = t.detach().cpu().numpy().astype(dtype, copy=False)
                return np.ascontiguousarray(arr)
            return np.ascontiguousarray(t.detach().cpu().numpy())

        if self._array is not None:
            arr = self._array
        elif self._zip_storage is not None:
            raw = self._zip_storage.read_bytes()
            arr = _decode_buffer_to_ndarray(
                raw,
                dtype_name=self.dtype_name,
                shape=self.shape,
                storage_offset=self._storage_offset,
                stride=self._stride,
                byteorder=self._zip_storage.byteorder,
            )
        elif self._safetensors_path is not None:
            with open(self._safetensors_path, "rb") as fh:
                fh.seek(self._safetensors_offset)
                raw = fh.read(self._safetensors_length)
            arr = _decode_buffer_to_ndarray(
                raw,
                dtype_name=self.dtype_name,
                shape=self.shape,
                byteorder="little",
            )
        else:
            raise RuntimeError("LazyTensor has no backing data source.")

        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype, copy=False)
        return np.ascontiguousarray(arr)

    def __repr__(self) -> str:
        return f"LazyTensor(shape={self.shape}, dtype={self.dtype_name})"


def tensor_to_numpy(tensor: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert a LazyTensor, np.ndarray, or torch.Tensor into a contiguous NumPy array."""
    if isinstance(tensor, LazyTensor):
        return tensor.to_numpy(dtype=dtype)
    if isinstance(tensor, np.ndarray):
        arr = tensor if dtype is None else tensor.astype(dtype, copy=False)
        return np.ascontiguousarray(arr)
    # Real torch.Tensor fallback
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu"):
        import torch

        t = tensor.detach()
        if dtype == np.float16:
            t = t.to(torch.float16)
        elif dtype == np.float32:
            t = t.to(torch.float32)
        arr = t.cpu().numpy()
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype, copy=False)
        return np.ascontiguousarray(arr)
    raise TypeError(f"Unsupported tensor object type: {type(tensor)!r}")


def tensor_shape(tensor: Any) -> Tuple[int, ...]:
    if isinstance(tensor, LazyTensor):
        return tensor.shape
    if hasattr(tensor, "shape"):
        return tuple(int(d) for d in tensor.shape)
    raise TypeError(f"Cannot determine shape of {type(tensor)!r}")


def tensor_dtype_name(tensor: Any) -> str:
    if isinstance(tensor, LazyTensor):
        return tensor.dtype_name
    if isinstance(tensor, np.ndarray):
        return str(tensor.dtype)
    if hasattr(tensor, "dtype"):
        return str(tensor.dtype).replace("torch.", "")
    return "unknown"


class _StubObject:
    """Safe container for arbitrary non-tensor metadata objects inside PyTorch pickles."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])
        else:
            self._state = state

    def __getitem__(self, key: str) -> Any:
        return self.__dict__[key]

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def get(self, key: str, default: Any = None) -> Any:
        return self.__dict__.get(key, default)

    def keys(self):
        return self.__dict__.keys()


def _rebuild_tensor_v2(
    storage: Any,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> LazyTensor:
    if not isinstance(storage, _LazyZipStorage):
        raise ValueError(f"Unexpected storage type in checkpoint pickle: {type(storage)!r}")
    return LazyTensor(
        shape=tuple(int(d) for d in size),
        dtype_name=storage.dtype_name,
        zip_storage=storage,
        storage_offset=int(storage_offset),
        stride=tuple(int(s) for s in stride),
    )


def _rebuild_tensor(
    storage: Any,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
) -> LazyTensor:
    return _rebuild_tensor_v2(storage, storage_offset, size, stride)


def _rebuild_parameter(data: Any, requires_grad: bool = False, backward_hooks: Any = None) -> Any:
    return data


def _rebuild_parameter_with_state(
    data: Any,
    requires_grad: bool = False,
    backward_hooks: Any = None,
    state: Any = None,
) -> Any:
    return data


def _rebuild_device_tensor_from_numpy(
    data: Any,
    dtype: Any = None,
    device: Any = None,
    requires_grad: bool = False,
) -> LazyTensor:
    arr = np.asarray(data)
    return LazyTensor(shape=arr.shape, dtype_name=str(arr.dtype), array=arr)


def _rebuild_from_type_v2(func: Any, new_type: Any, args: Tuple[Any, ...], state: Any = None) -> Any:
    return func(*args)


def _numpy_reconstruct(subtype: Any, shape: Any, dtype: Any) -> np.ndarray:
    return np.empty(shape, dtype=dtype)


class _TorchZipUnpickler(pickle.Unpickler):
    """Restricted unpickler decoding PyTorch ZIP archives directly into LazyTensors."""

    def __init__(self, file_obj: io.BufferedIOBase, zip_file: zipfile.ZipFile, prefix: str, byteorder: str) -> None:
        super().__init__(file_obj)
        self._zip_file = zip_file
        self._prefix = prefix
        self._byteorder = byteorder
        self._storage_cache: Dict[str, _LazyZipStorage] = {}

    def persistent_load(self, saved_id: Any) -> Any:
        if not isinstance(saved_id, tuple) or not saved_id or saved_id[0] != "storage":
            return _StubObject(saved_id=saved_id)
        _, storage_type, key, _location, numel = saved_id[:5]
        dtype_name = (
            storage_type.dtype_name
            if isinstance(storage_type, _StorageTypeMarker)
            else _TORCH_STORAGE_DTYPE_MAP.get(getattr(storage_type, "__name__", ""), "float32")
        )
        cache_key = f"{key}:{dtype_name}"
        if cache_key not in self._storage_cache:
            member_path = f"{self._prefix}data/{key}"
            self._storage_cache[cache_key] = _LazyZipStorage(
                zip_file=self._zip_file,
                member_path=member_path,
                dtype_name=dtype_name,
                numel=int(numel),
                byteorder=self._byteorder,
            )
        return self._storage_cache[cache_key]

    def find_class(self, module: str, name: str) -> Any:
        # 1. Core Python builtins & safe stdlib containers
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "builtins" and name in {"dict", "list", "tuple", "set", "frozenset", "slice", "range", "bytes", "bytearray", "complex"}:
            return getattr(__builtins__, name) if hasattr(__builtins__, name) else __builtins__[name]
        if module == "_codecs" and name == "encode":
            return codecs.encode
        if module == "functools" and name == "partial":
            return functools.partial

        # 2. PyTorch tensor & storage reconstruction primitives
        if module == "torch" and name in _TORCH_STORAGE_DTYPE_MAP:
            return _StorageTypeMarker(_TORCH_STORAGE_DTYPE_MAP[name])
        if module == "torch.storage" and name in _TORCH_STORAGE_DTYPE_MAP:
            return _StorageTypeMarker(_TORCH_STORAGE_DTYPE_MAP[name])
        if module == "torch._utils":
            mapping = {
                "_rebuild_tensor_v2": _rebuild_tensor_v2,
                "_rebuild_tensor": _rebuild_tensor,
                "_rebuild_parameter": _rebuild_parameter,
                "_rebuild_parameter_with_state": _rebuild_parameter_with_state,
                "_rebuild_device_tensor_from_numpy": _rebuild_device_tensor_from_numpy,
                "_rebuild_from_type_v2": _rebuild_from_type_v2,
            }
            if name in mapping:
                return mapping[name]
        if module == "torch" and name == "Size":
            return tuple

        # 3. NumPy scalar / dtype objects often saved inside training configs
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name == "scalar":
            return np.core.multiarray.scalar if hasattr(np, "core") else np._core.multiarray.scalar
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name == "_reconstruct":
            return _numpy_reconstruct
        if module == "numpy" and name in {"dtype", "ndarray"}:
            return getattr(np, name)

        # 4. GPT-SoVITS HParams
        if module == "utils" and name == "HParams":
            return _converter_utils.HParams

        # 5. Any other harmless metadata class (OmegaConf, Lightning, AttrDict, Path, etc.)
        return _StubObject


class CheckpointArchive:
    """Context-managed checkpoint handle supporting lazy reads without requiring PyTorch."""

    def __init__(
        self,
        path: str,
        payload: Any,
        header_magic: bytes,
        file_format: str,
        zip_file: Optional[zipfile.ZipFile] = None,
        raw_file: Optional[io.IOBase] = None,
    ) -> None:
        self.path = path
        self.payload = payload
        self.header_magic = header_magic
        self.file_format = file_format
        self._zip_file = zip_file
        self._raw_file = raw_file

    def close(self) -> None:
        if self._zip_file is not None:
            try:
                self._zip_file.close()
            finally:
                self._zip_file = None
        if self._raw_file is not None:
            try:
                self._raw_file.close()
            finally:
                self._raw_file = None

    def __enter__(self) -> "CheckpointArchive":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _load_safetensors_lazy(path: str) -> CheckpointArchive:
    with open(path, "rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size ({header_len} bytes): {path}")
        header_json = json.loads(fh.read(header_len).decode("utf-8"))

    data_base = 8 + header_len
    tensors: "OrderedDict[str, LazyTensor]" = OrderedDict()
    metadata = header_json.get("__metadata__", {})
    for key, info in header_json.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        dtype_code = info.get("dtype", "F32")
        dtype_name = _SAFETENSORS_DTYPE_MAP.get(dtype_code)
        if dtype_name is None:
            continue
        start, end = info["data_offsets"]
        tensors[key] = LazyTensor(
            shape=tuple(int(d) for d in info["shape"]),
            dtype_name=dtype_name,
            safetensors_path=path,
            safetensors_offset=data_base + int(start),
            safetensors_length=int(end) - int(start),
        )
    return CheckpointArchive(
        path=path,
        payload={"weight": tensors, "metadata": metadata},
        header_magic=b"ST",
        file_format="safetensors",
    )


@contextlib.contextmanager
def _temporary_hparams_utils_module() -> Iterator[None]:
    """Temporarily provide `utils.HParams` during torch.load without clobbering existing `utils`."""
    prev_utils = sys.modules.get("utils")
    injected = False
    if prev_utils is None:
        sys.modules["utils"] = _converter_utils
        injected = True
    elif not hasattr(prev_utils, "HParams"):
        shim = types.ModuleType("utils")
        shim.__dict__.update(prev_utils.__dict__)
        shim.HParams = _converter_utils.HParams  # type: ignore[attr-defined]
        sys.modules["utils"] = shim
        injected = True
    try:
        yield
    finally:
        if injected:
            if prev_utils is None:
                sys.modules.pop("utils", None)
            else:
                sys.modules["utils"] = prev_utils


def open_checkpoint(path: str) -> CheckpointArchive:
    """Open a `.pth`, `.ckpt`, or `.safetensors` checkpoint lazily (zero-PyTorch for ZIP & safetensors)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    if path.lower().endswith(".safetensors"):
        return _load_safetensors_lazy(path)

    with open(path, "rb") as fh:
        header = fh.read(2)

    patch_pk = header != b"PK" and header in SOVITS_HEADER_MAP
    raw_file = _PatchedHeaderFile(path, patch_pk=patch_pk)
    try:
        zf = zipfile.ZipFile(raw_file, "r")
        pkl_members = [name for name in zf.namelist() if name.endswith("/data.pkl") or name == "data.pkl"]
        if not pkl_members:
            zf.close()
            raw_file.close()
            raise zipfile.BadZipFile("No data.pkl found inside ZIP archive.")
        pkl_name = pkl_members[0]
        prefix = pkl_name[: -len("data.pkl")]
        byteorder = "little"
        bo_name = f"{prefix}byteorder"
        if bo_name in zf.namelist():
            bo_raw = zf.read(bo_name).decode("ascii", errors="ignore").strip().lower()
            if bo_raw in {"little", "big"}:
                byteorder = bo_raw

        with zf.open(pkl_name, "r") as pkl_stream:
            payload = _TorchZipUnpickler(pkl_stream, zf, prefix=prefix, byteorder=byteorder).load()
        return CheckpointArchive(
            path=path,
            payload=payload,
            header_magic=header,
            file_format="pytorch_zip",
            zip_file=zf,
            raw_file=raw_file,
        )
    except zipfile.BadZipFile:
        raw_file.close()
        # Fallback for ancient pre-PyTorch-1.6 non-ZIP pickle/tar checkpoints
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                f"Checkpoint '{os.path.basename(path)}' is not a standard PyTorch ZIP or safetensors archive "
                f"(legacy pre-1.6 pickle format). Please install PyTorch (`pip install torch`) to load it."
            ) from exc

        with _temporary_hparams_utils_module():
            try:
                if patch_pk:
                    with open(path, "rb") as fh:
                        bio = io.BytesIO(b"PK" + fh.read()[2:])
                    payload = torch.load(bio, map_location="cpu", weights_only=False)
                else:
                    try:
                        payload = torch.load(path, map_location="cpu", weights_only=True)
                    except Exception:
                        payload = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise RuntimeError(f"Failed to load legacy checkpoint '{path}': {exc}") from exc

        return CheckpointArchive(
            path=path,
            payload=payload,
            header_magic=header,
            file_format="pytorch_legacy",
        )


# ---------------------------------------------------------------------------
# State-dict extraction & key normalization
# ---------------------------------------------------------------------------

def _is_tensor_like(val: Any) -> bool:
    return isinstance(val, (LazyTensor, np.ndarray)) or (hasattr(val, "shape") and hasattr(val, "dtype"))


def _looks_like_state_dict(obj: Any) -> bool:
    if not isinstance(obj, Mapping) or not obj:
        return False
    sample = list(obj.values())[:8]
    return any(_is_tensor_like(v) for v in sample)


def extract_sovits_state_dict(payload: Any) -> Dict[str, Any]:
    """Extract SoVITS weight dictionary from inference `.pth`, training `G_*.pth`, or safetensors."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unexpected SoVITS checkpoint root type: {type(payload)!r}")

    for candidate_key in ("weight", "model", "state_dict", "net_g"):
        sub = payload.get(candidate_key)
        if _looks_like_state_dict(sub):
            return _normalize_sovits_keys(sub)

    if _looks_like_state_dict(payload):
        return _normalize_sovits_keys(payload)

    raise KeyError(
        f"Could not locate SoVITS weights in checkpoint. Top-level keys: {list(payload.keys())[:15]}"
    )


def _normalize_sovits_keys(raw_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize prefixes (module., vq_model.) and PyTorch 2.1+ parametrizations weight_norm keys."""
    out: Dict[str, Any] = {}
    for raw_key, val in raw_dict.items():
        if not _is_tensor_like(val):
            continue
        key = str(raw_key)
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("vq_model."):
            key = key[len("vq_model."):]
        # Normalize PyTorch >= 2.1 parametrizations.weight_norm naming
        if ".parametrizations.weight.original0" in key:
            key = key.replace(".parametrizations.weight.original0", ".weight_g")
        elif ".parametrizations.weight.original1" in key:
            key = key.replace(".parametrizations.weight.original1", ".weight_v")
        out[key] = val
    return out


def extract_gpt_state_dict(payload: Any) -> Dict[str, Any]:
    """Extract GPT (T2S) weight dictionary from exported `.ckpt`, Lightning `.ckpt`, or safetensors."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unexpected GPT checkpoint root type: {type(payload)!r}")

    for candidate_key in ("weight", "state_dict", "model"):
        sub = payload.get(candidate_key)
        if _looks_like_state_dict(sub):
            return _normalize_gpt_keys(sub)

    if _looks_like_state_dict(payload):
        return _normalize_gpt_keys(payload)

    raise KeyError(
        f"Could not locate GPT weights in checkpoint. Top-level keys: {list(payload.keys())[:15]}"
    )


def _normalize_gpt_keys(raw_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize GPT checkpoint keys into canonical `model.<...>` form."""
    out: Dict[str, Any] = {}
    for raw_key, val in raw_dict.items():
        if not _is_tensor_like(val):
            continue
        key = str(raw_key)
        for prefix in ("module.", "t2s_model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        # Store both canonical `model.<...>` and bare `<...>` if needed; canonical key is `model.<...>`
        if not key.startswith("model."):
            out[f"model.{key}"] = val
        else:
            out[key] = val
    return out


def resolve_gpt_tensor(gpt_state_dict: Mapping[str, Any], onnx_key: str) -> Optional[Any]:
    """Look up a GPT ONNX key across `h.` / `transformer_encoder.` and `model.` / bare naming variants."""
    candidates = [
        f"model.{onnx_key.replace('transformer_encoder', 'h')}",
        onnx_key.replace("transformer_encoder", "h"),
        f"model.{onnx_key}",
        onnx_key,
    ]
    if onnx_key.startswith("encoder."):
        bare = onnx_key[len("encoder."):]
        candidates = [f"model.{bare}", bare] + candidates

    for cand in candidates:
        tensor = gpt_state_dict.get(cand)
        if tensor is not None:
            return tensor
    return None


def resolve_sovits_tensor(sovits_state_dict: Mapping[str, Any], onnx_key: str) -> Optional[Any]:
    """Look up a SoVITS ONNX key across `vq_model.` / `vits.` / bare naming variants."""
    bare = onnx_key
    for prefix in ("vq_model.", "vits."):
        if bare.startswith(prefix):
            bare = bare[len(prefix):]
            break
    for cand in (bare, onnx_key, f"vq_model.{bare}"):
        tensor = sovits_state_dict.get(cand)
        if tensor is not None:
            return tensor
    return None


# ---------------------------------------------------------------------------
# Architecture detection & inspection
# ---------------------------------------------------------------------------

def detect_sovits_architecture(
    sovits_state_dict: Mapping[str, Any],
    header_magic: bytes = b"PK",
    config: Any = None,
) -> Dict[str, Any]:
    """Detect exact GPT-SoVITS SoVITS architecture (`v2`, `v2Pro`, `v2ProPlus`, `v1`, `v3`, `v4`) from weights."""
    keys = set(sovits_state_dict.keys())
    issues: List[str] = []

    # 1. Check v3/v4 (CFM / DiT vocoder architectures)
    has_cfm = any(k.startswith(("cfm.", "dit.")) or ".cfm." in k for k in keys)
    if header_magic == b"03" or (has_cfm and header_magic != b"04"):
        return {
            "model_type": "v3",
            "supported": False,
            "reason": "GPT-SoVITS v3 uses a CFM/BigVGAN diffusion vocoder; Genie ONNX currently supports v2, v2Pro, and v2ProPlus.",
            "issues": ["Unsupported architecture: v3 (CFM/BigVGAN)."],
        }
    if header_magic == b"04":
        return {
            "model_type": "v4",
            "supported": False,
            "reason": "GPT-SoVITS v4 uses a 48kHz flow-matching vocoder; Genie ONNX currently supports v2, v2Pro, and v2ProPlus.",
            "issues": ["Unsupported architecture: v4."],
        }

    # 2. Check key structural tensors
    has_sv_emb = "sv_emb.weight" in keys and "ge_to512.weight" in keys
    conv_pre = sovits_state_dict.get("dec.conv_pre.weight")
    ups0 = sovits_state_dict.get("dec.ups.0.weight_v")
    dec_cond = sovits_state_dict.get("dec.cond.weight")
    text_emb = sovits_state_dict.get("enc_p.text_embedding.weight")

    ups_init_ch = int(tensor_shape(conv_pre)[0]) if conv_pre is not None else None
    ups0_kernel = int(tensor_shape(ups0)[2]) if ups0 is not None and len(tensor_shape(ups0)) >= 3 else None
    gin_channels = int(tensor_shape(dec_cond)[1]) if dec_cond is not None and len(tensor_shape(dec_cond)) >= 2 else None
    vocab_size = int(tensor_shape(text_emb)[0]) if text_emb is not None else None

    # Sample primary dtype
    sample_tensor = conv_pre or text_emb or next(iter(sovits_state_dict.values()), None)
    primary_dtype = tensor_dtype_name(sample_tensor) if sample_tensor is not None else "unknown"

    if has_sv_emb:
        if ups_init_ch == 768 or ups0_kernel == 20:
            model_type = "v2ProPlus"
        elif ups_init_ch == 512 or ups0_kernel == 16:
            model_type = "v2Pro"
        elif header_magic == b"06":
            model_type = "v2ProPlus"
        elif header_magic == b"05":
            model_type = "v2Pro"
        else:
            model_type = "v2ProPlus"
            issues.append(
                f"Unusual v2Pro-series decoder dims (upsample_initial_channel={ups_init_ch}, ups0_kernel={ups0_kernel})."
            )
        supported = True
        reason = None
    elif vocab_size == 322:
        model_type = "v1"
        supported = False
        reason = "GPT-SoVITS v1 (322-token phoneme vocab) is not compatible with Genie v2 (732-token vocab)."
        issues.append(reason)
    elif vocab_size == 732 or (ups_init_ch == 512 and gin_channels == 512):
        model_type = "v2"
        supported = True
        reason = None
    else:
        # Fallback to config or header magic
        cfg_version = None
        if isinstance(config, Mapping):
            model_cfg = config.get("model")
            if isinstance(model_cfg, Mapping):
                cfg_version = model_cfg.get("version")
        elif hasattr(config, "model") and hasattr(config.model, "version"):
            cfg_version = getattr(config.model, "version")

        model_type = str(cfg_version) if cfg_version else SOVITS_HEADER_MAP.get(header_magic, "unknown")
        supported = model_type in {"v2", "v2Pro", "v2ProPlus"}
        reason = None if supported else f"Unrecognized SoVITS architecture '{model_type}'."
        if reason:
            issues.append(reason)

    return {
        "model_type": model_type,
        "supported": supported,
        "reason": reason,
        "has_prompt_encoder": has_sv_emb,
        "upsample_initial_channel": ups_init_ch,
        "upsample_first_kernel": ups0_kernel,
        "gin_channels": gin_channels,
        "vocab_size": vocab_size,
        "dtype": primary_dtype,
        "tensor_count": len(sovits_state_dict),
        "issues": issues,
    }


def inspect_checkpoint(pth_path: str, ckpt_path: Optional[str] = None) -> Dict[str, Any]:
    """Fast, low-RAM inspection of a SoVITS `.pth` (and optional GPT `.ckpt`) without requiring PyTorch."""
    with open_checkpoint(pth_path) as pth_arc:
        sovits_sd = extract_sovits_state_dict(pth_arc.payload)
        cfg = pth_arc.payload.get("config") if isinstance(pth_arc.payload, Mapping) else None
        info = detect_sovits_architecture(sovits_sd, header_magic=pth_arc.header_magic, config=cfg)
        info["pth_path"] = os.path.abspath(pth_path)
        info["pth_size_bytes"] = os.path.getsize(pth_path)
        info["pth_format"] = pth_arc.file_format
        info["header_magic"] = pth_arc.header_magic.decode("latin1")

    if ckpt_path is not None:
        with open_checkpoint(ckpt_path) as ckpt_arc:
            gpt_sd = extract_gpt_state_dict(ckpt_arc.payload)
            ar_text = resolve_gpt_tensor(gpt_sd, "encoder.ar_text_embedding.word_embeddings.weight")
            ar_pred = resolve_gpt_tensor(gpt_sd, "ar_predict_layer.weight")
            gpt_vocab = int(tensor_shape(ar_text)[0]) if ar_text is not None else None
            info["ckpt_path"] = os.path.abspath(ckpt_path)
            info["ckpt_size_bytes"] = os.path.getsize(ckpt_path)
            info["ckpt_format"] = ckpt_arc.file_format
            info["gpt_tensor_count"] = len(gpt_sd)
            info["gpt_vocab_size"] = gpt_vocab
            info["gpt_dtype"] = tensor_dtype_name(ar_pred) if ar_pred is not None else "unknown"
            if gpt_vocab is not None and gpt_vocab != 732:
                info["supported"] = False
                msg = f"GPT phoneme vocab size is {gpt_vocab} (expected 732 for GPT-SoVITS v2/v2Pro/v2ProPlus)."
                info["reason"] = msg
                info["issues"].append(msg)

    return info


# ---------------------------------------------------------------------------
# Backward-compatible helpers
# ---------------------------------------------------------------------------

def load_sovits_model(pth_path: str, device: str = "cpu") -> Dict[str, Any]:
    """Load SoVITS checkpoint (keeps legacy `{'weight': ...}` dict contract, PyTorch optional)."""
    try:
        import torch

        with open(pth_path, "rb") as f:
            meta = f.read(2)
        with _temporary_hparams_utils_module():
            if meta != b"PK" and meta in SOVITS_HEADER_MAP:
                with open(pth_path, "rb") as f:
                    data = b"PK" + f.read()[2:]
                raw = torch.load(io.BytesIO(data), map_location=device, weights_only=False)
            else:
                raw = torch.load(pth_path, map_location=device, weights_only=False)
        if isinstance(raw, dict):
            if "weight" not in raw:
                raw = dict(raw)
                raw["weight"] = extract_sovits_state_dict(raw)
            else:
                raw = dict(raw)
                raw["weight"] = _normalize_sovits_keys(raw["weight"])
        return raw
    except ImportError:
        with open_checkpoint(pth_path) as arc:
            sd = extract_sovits_state_dict(arc.payload)
            materialized = {k: tensor_to_numpy(v, dtype=None) for k, v in sd.items()}
            return {"weight": materialized}


def load_gpt_model(ckpt_path: str, device: str = "cpu") -> Dict[str, Any]:
    """Load GPT checkpoint (keeps legacy `{'weight': ...}` dict contract, handles PyTorch 2.6+ & Lightning)."""
    try:
        import torch

        with _temporary_hparams_utils_module():
            try:
                raw = torch.load(ckpt_path, map_location=device, weights_only=True)
            except Exception:
                raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(raw, dict):
            raw = dict(raw)
            raw["weight"] = extract_gpt_state_dict(raw)
        return raw
    except ImportError:
        with open_checkpoint(ckpt_path) as arc:
            sd = extract_gpt_state_dict(arc.payload)
            materialized = {k: tensor_to_numpy(v, dtype=None) for k, v in sd.items()}
            return {"weight": materialized}
