"""
不再新建 .bin 文件。
修改后内存: 6448 MB
修改前内存: 5952 MB
"""

import gc
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime
from onnxruntime import InferenceSession
from tokenizers import Tokenizer

from .Core.Resources import (HUBERT_MODEL_DIR, SV_MODEL, ROBERTA_MODEL_DIR, ensure_vocoder_onnx)
from .Core.ModelOptimizer import (
    T2S_PRECISION_INT8,
    create_cpu_session_options,
    create_session_from_proto,
    fold_vits_weight_norm_proto,
    get_aux_model_precision,
    get_cfm_precision,
    get_max_cached_character_models,
    get_memory_profile,
    get_t2s_precision,
    inject_fp16_external_data_memmap,
    open_fp16_memmap,
    optimize_cfm_dit_proto,
    optimize_generic_linear_int8_proto,
    optimize_t2s_decoder_proto,
    should_use_external_initializers,
    trim_process_memory,
)
from .Utils.Utils import LRUCacheDict

onnxruntime.set_default_logger_severity(3)
logger = logging.getLogger(__name__)


class GSVModelFile:
    T2S_ENCODER_FP32: str = 't2s_encoder_fp32.onnx'

    T2S_FIRST_STAGE_DECODER_FP32: str = 't2s_first_stage_decoder_fp32.onnx'
    T2S_FIRST_STAGE_DECODER_FP16: str = 't2s_first_stage_decoder_fp16.onnx'
    T2S_STAGE_DECODER_FP32: str = 't2s_stage_decoder_fp32.onnx'
    T2S_STAGE_DECODER_FP16: str = 't2s_stage_decoder_fp16.onnx'
    T2S_DECODER_WEIGHT_FP16: str = 't2s_shared_fp16.bin'

    VITS_FP32: str = 'vits_fp32.onnx'
    VITS_WEIGHT_FP16: str = 'vits_fp16.bin'

    PROMPT_ENCODER: str = 'prompt_encoder_fp32.onnx'
    PROMPT_ENCODER_WEIGHT_FP16: str = 'prompt_encoder_fp16.bin'

    # V4 / V5 (v5dev / v5turbo) CFM + 48kHz HiFi-GAN artifacts
    V4_REF_ENC: str = 'v4_ref_enc_fp32.onnx'
    V4_REF_ENC_WEIGHT_FP16: str = 'v4_ref_enc_fp16.bin'
    V4_ENCP: str = 'v4_encp_fp32.onnx'
    V4_ENCP_WEIGHT_FP16: str = 'v4_encp_fp16.bin'
    CFM_COND: str = 'cfm_cond_fp32.onnx'
    CFM_COND_WEIGHT_FP16: str = 'cfm_cond_fp16.bin'
    CFM_DIT: str = 'cfm_dit_fp32.onnx'
    CFM_DIT_WEIGHT_FP16: str = 'cfm_dit_fp16.bin'
    VOCODER: str = 'vocoder_fp32.onnx'
    VOCODER_WEIGHT_FP16: str = 'vocoder_fp16.bin'
    MODEL_CONFIG: str = 'model_config.json'

    HUBERT_MODEL = os.path.join(HUBERT_MODEL_DIR, "chinese-hubert-base.onnx")
    HUBERT_MODEL_WEIGHT_FP16 = os.path.join(HUBERT_MODEL_DIR, "chinese-hubert-base_weights_fp16.bin")

    ROBERTA_MODEL = os.path.join(ROBERTA_MODEL_DIR, 'RoBERTa.onnx')
    ROBERTA_TOKENIZER = os.path.join(ROBERTA_MODEL_DIR, 'roberta_tokenizer')


@dataclass
class GSVModel:
    LANGUAGE: str
    T2S_ENCODER: InferenceSession
    T2S_FIRST_STAGE_DECODER: InferenceSession
    T2S_STAGE_DECODER: InferenceSession
    VITS: Optional[InferenceSession]
    PROMPT_ENCODER: Optional[InferenceSession] = None
    PROMPT_ENCODER_PATH: Optional[str] = None
    MODEL_TYPE: str = "v2"
    SAMPLE_RATE: int = 32000
    REF_ENC: Optional[InferenceSession] = None
    ENCP: Optional[InferenceSession] = None
    CFM_COND: Optional[InferenceSession] = None
    CFM_DIT: Optional[InferenceSession] = None
    VOCODER: Optional[InferenceSession] = None
    CFM_CONFIG: Optional[Dict[str, Any]] = None


# 去重候选目录，同时保留搜索顺序，避免重复扫描相同路径。
def _unique_paths(paths: List[str]) -> List[str]:
    result: List[str] = []
    seen: set[str] = set()
    for path in paths:
        normalized = os.path.normpath(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


# 原实现假设 RoBERTa 资源始终采用固定本地目录布局
# （RoBERTa.onnx + roberta_tokenizer/tokenizer.json）。
# 这里保留这套旧布局优先级，同时补充对 Hugging Face ONNX 目录布局的搜索，
# 这样既不破坏旧用法，也能兼容新的导出结果。
def candidate_roberta_dirs(base_dir: str = ROBERTA_MODEL_DIR) -> List[str]:
    dirs = [base_dir]
    genie_data_dir = os.path.dirname(os.path.normpath(base_dir))
    if os.path.isdir(genie_data_dir):
        for entry in os.scandir(genie_data_dir):
            if entry.is_dir() and "roberta" in entry.name.lower():
                dirs.append(entry.path)
    return _unique_paths(dirs)


# 同时解析模型文件和 tokenizer 路径。
# 这是因为较新的 ONNX 导出结果可能使用 model.onnx / model_fp16.onnx
# + tokenizer.json，而不是原先写死的 RoBERTa.onnx + roberta_tokenizer 布局。
def resolve_roberta_assets(base_dir: str = ROBERTA_MODEL_DIR) -> Tuple[Optional[str], Optional[str]]:
    model_names = ("RoBERTa.onnx", "model.onnx", "model_fp16.onnx")
    tokenizer_rel_paths = (
        os.path.join("roberta_tokenizer", "tokenizer.json"),
        "tokenizer.json",
    )

    for directory in candidate_roberta_dirs(base_dir):
        model_path = next(
            (os.path.join(directory, name) for name in model_names if os.path.isfile(os.path.join(directory, name))),
            None,
        )
        if model_path is None and os.path.isdir(directory):
            fallback_onnx = sorted(
                entry.path
                for entry in os.scandir(directory)
                if entry.is_file() and entry.name.lower().endswith(".onnx")
            )
            if fallback_onnx:
                model_path = fallback_onnx[0]
        tokenizer_path = next(
            (
                os.path.join(directory, rel_path)
                for rel_path in tokenizer_rel_paths
                if os.path.isfile(os.path.join(directory, rel_path))
            ),
            None,
        )
        if model_path and tokenizer_path:
            return model_path, tokenizer_path

    return None, None


def load_session_with_fp16_conversion(
        onnx_path: str,
        fp16_bin_path: str,
        providers: List[str],
        sess_options: Optional[onnxruntime.SessionOptions] = None,
        role: str = "default",
        fp16_memmap: Optional[np.ndarray] = None,
        shared_weight_cache: Optional[Dict[str, Tuple[np.ndarray, ...]]] = None,
        t2s_precision: Optional[str] = None,
        shared_ort_values: Optional[Dict[str, onnxruntime.OrtValue]] = None,
) -> InferenceSession:
    """
    读取 ONNX 和 FP16 权重文件，通过 memmap 流式转换并在内存中执行 CPU 图优化/量化，
    使用 ORT 外部初始化器零拷贝注入权重后直接创建 InferenceSession，避免大体积 protobuf 序列化峰值内存。
    """
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX Model not found: {onnx_path}")
    if fp16_memmap is None and not os.path.exists(fp16_bin_path):
        raise FileNotFoundError(f"FP16 Weight file not found: {fp16_bin_path}")

    if sess_options is None:
        sess_options = create_cpu_session_options(role=role)

    model_proto = onnx.load(onnx_path, load_external_data=False)
    fp16_arr = fp16_memmap if fp16_memmap is not None else open_fp16_memmap(fp16_bin_path)
    ext_inits: Optional[Dict[str, np.ndarray]] = (
        {}
        if (should_use_external_initializers() and hasattr(sess_options, "add_external_initializers"))
        else None
    )

    if role == "t2s_stage":
        model_proto, _ = optimize_t2s_decoder_proto(
            model_proto,
            fp16_arr=fp16_arr,
            is_stage=True,
            precision=t2s_precision,
            shared_weight_cache=shared_weight_cache,
            external_initializers=ext_inits,
        )
    elif role == "t2s_first":
        model_proto, _ = optimize_t2s_decoder_proto(
            model_proto,
            fp16_arr=fp16_arr,
            is_stage=False,
            precision=t2s_precision,
            shared_weight_cache=shared_weight_cache,
            external_initializers=ext_inits,
        )
    elif role == "vits":
        model_proto, _ = fold_vits_weight_norm_proto(
            model_proto,
            fp16_arr=fp16_arr,
            external_initializers=ext_inits,
        )
    elif role == "cfm_dit":
        model_proto, q_ops = optimize_cfm_dit_proto(
            model_proto,
            fp16_arr=fp16_arr,
            external_initializers=ext_inits,
        )
        if q_ops > 0:
            logger.info("Quantized %d linear ops in V4/V5 CFM DiT to dynamic INT8.", q_ops)
    elif role == "hubert" and get_aux_model_precision("hubert") == T2S_PRECISION_INT8:
        model_proto, q_ops = optimize_generic_linear_int8_proto(
            model_proto,
            fp16_arr=fp16_arr,
            external_initializers=ext_inits,
        )
        if q_ops > 0:
            logger.info("Quantized %d linear ops in CN-HuBERT to dynamic INT8.", q_ops)
    else:
        inject_fp16_external_data_memmap(model_proto, fp16_arr, external_initializers=ext_inits)

    try:
        session = create_session_from_proto(
            model_proto,
            providers=providers,
            sess_options=sess_options,
            external_initializers=ext_inits,
            shared_ort_values=shared_ort_values,
        )
        return session
    except Exception as e:
        logger.error(f"Failed to load in-memory model {os.path.basename(onnx_path)}: {e}")
        raise e
    finally:
        if ext_inits is not None:
            ext_inits.clear()


class ModelManager:
    def __init__(self):
        self.character_to_model: Dict[str, Dict[str, Optional[InferenceSession]]] = LRUCacheDict(
            capacity=get_max_cached_character_models()
        )
        self.character_to_language: Dict[str, str] = {}
        self.character_model_paths: Dict[str, str] = {}
        self.character_model_meta: Dict[str, Dict[str, Any]] = {}
        self._character_last_used: Dict[str, float] = {}
        self._shared_last_used: Dict[str, float] = {}
        self.providers = ["CPUExecutionProvider"]

        self.cn_hubert: Optional[InferenceSession] = None
        self.speaker_verification_model: Optional[InferenceSession] = None
        self.roberta_model: Optional[InferenceSession] = None
        self.roberta_tokenizer: Optional[Tokenizer] = None
        self.vocoders: Dict[str, InferenceSession] = {}

    def touch_shared(self, name: str) -> None:
        self._shared_last_used[name] = time.monotonic()

    def loaded_session_characters(self) -> List[str]:
        return sorted(self.character_to_model.keys())

    def load_roberta_model(self) -> bool:
        if os.getenv("GENIE_ENABLE_ROBERTA", "1").strip().lower() in {"0", "false", "no", "off"}:
            return False

        # 将原来的“固定路径加载”替换为“先解析资源路径再加载”。
        # 这样历史本地目录布局和 Hugging Face ONNX 布局都能正常工作。
        if self.roberta_model is not None and self.roberta_tokenizer is not None:
            self.touch_shared("roberta")
            return True

        model_path, tokenizer_path = resolve_roberta_assets()
        if not model_path or not tokenizer_path:
            logger.warning(
                "RoBERTa assets not found. Looked under: %s",
                ", ".join(candidate_roberta_dirs()),
            )
            return False

        try:
            sess_options = create_cpu_session_options(role="roberta")
            roberta_precision = get_aux_model_precision("roberta")
            loaded_session: Optional[InferenceSession] = None
            if roberta_precision == T2S_PRECISION_INT8:
                try:
                    ext_inits: Optional[Dict[str, np.ndarray]] = (
                        {}
                        if (should_use_external_initializers() and hasattr(sess_options, "add_external_initializers"))
                        else None
                    )
                    proto = onnx.load(model_path, load_external_data=True)
                    proto, q_ops = optimize_generic_linear_int8_proto(
                        proto,
                        external_initializers=ext_inits,
                    )
                    if q_ops > 0:
                        loaded_session = create_session_from_proto(
                            proto,
                            providers=self.providers,
                            sess_options=sess_options,
                            external_initializers=ext_inits,
                        )
                        logger.info("Loaded RoBERTa with %d dynamic INT8 linear ops from %s", q_ops, model_path)
                    else:
                        del proto
                    if ext_inits is not None:
                        ext_inits.clear()
                except Exception as opt_exc:
                    logger.warning("RoBERTa INT8 optimization fell back to raw ONNX: %s", opt_exc)
                    loaded_session = None

            if loaded_session is None:
                loaded_session = onnxruntime.InferenceSession(
                    model_path,
                    providers=self.providers,
                    sess_options=sess_options,
                )

            self.roberta_model = loaded_session
            self.roberta_tokenizer = Tokenizer.from_file(tokenizer_path)
            self.touch_shared("roberta")
            trim_process_memory()
            logger.info("Successfully loaded RoBERTa model from %s", model_path)
            return True
        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{model_path}'.\n"
                f"Details: {e}"
            )
        return False

    def load_sv_model(self, model_path: str = SV_MODEL) -> bool:
        if self.speaker_verification_model is not None:
            self.touch_shared("sv")
            return True
        try:
            self.speaker_verification_model = onnxruntime.InferenceSession(
                model_path,
                providers=self.providers,
                sess_options=create_cpu_session_options(role="sv"),
            )
            self.touch_shared("sv")
            logger.info("Successfully loaded Speaker Verification model.")
            return True
        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{SV_MODEL}'.\n"
                f"Details: {e}"
            )
        return False

    def load_cn_hubert(self, model_path: str = GSVModelFile.HUBERT_MODEL) -> bool:
        if self.cn_hubert is not None:
            self.touch_shared("hubert")
            return True
        try:
            sess_options = create_cpu_session_options(role="hubert")
            # Hubert 也应用 memmap 流式转换逻辑
            if model_path == GSVModelFile.HUBERT_MODEL and os.path.exists(GSVModelFile.HUBERT_MODEL_WEIGHT_FP16):
                self.cn_hubert = load_session_with_fp16_conversion(
                    model_path,
                    GSVModelFile.HUBERT_MODEL_WEIGHT_FP16,
                    self.providers,
                    sess_options=sess_options,
                    role="hubert",
                )
            else:
                self.cn_hubert = onnxruntime.InferenceSession(
                    model_path,
                    providers=self.providers,
                    sess_options=sess_options,
                )
            self.touch_shared("hubert")
            trim_process_memory()
            logger.info("Successfully loaded CN_HuBERT model.")
            return True
        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{GSVModelFile.HUBERT_MODEL}'.\n"
                f"Details: {e}"
            )
        return False

    def load_vocoder(self, version: str = "v5") -> Optional[InferenceSession]:
        """Load and cache shared 48kHz HiFi-GAN vocoder session (`v4` or `v5`)."""
        canon = "v4" if version.strip().lower() == "v4" else "v5"
        if canon in self.vocoders and self.vocoders[canon] is not None:
            self.touch_shared(f"vocoder_{canon}")
            return self.vocoders[canon]
        try:
            onnx_path, bin_path = ensure_vocoder_onnx(canon)
            sess = load_session_with_fp16_conversion(
                onnx_path,
                bin_path,
                self.providers,
                sess_options=create_cpu_session_options(role="vocoder"),
                role="vocoder",
            )
            self.vocoders[canon] = sess
            self.touch_shared(f"vocoder_{canon}")
            trim_process_memory()
            logger.info("Successfully loaded shared 48kHz HiFi-GAN vocoder (%s).", canon)
            return sess
        except Exception as e:
            logger.error("Error: Failed to load shared %s vocoder: %s", canon, e)
            return None

    def get_character_meta(self, character_name: str) -> Dict[str, Any]:
        return dict(self.character_model_meta.get(character_name.lower(), {}))

    def get_character_sample_rate(self, character_name: str) -> int:
        meta = self.character_model_meta.get(character_name.lower())
        if meta and meta.get("sample_rate"):
            return int(meta["sample_rate"])
        model_dir = self.character_model_paths.get(character_name.lower(), "")
        cfg_path = os.path.join(model_dir, GSVModelFile.MODEL_CONFIG) if model_dir else ""
        if cfg_path and os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    return int(json.load(fh).get("sample_rate", 48000))
            except Exception:
                return 48000
        return 32000

    def get_character_model_type(self, character_name: str) -> str:
        meta = self.character_model_meta.get(character_name.lower())
        if meta and meta.get("model_type"):
            return str(meta["model_type"])
        return "v2"

    def get(self, character_name: str) -> Optional[GSVModel]:
        character_name = character_name.lower()
        language = self.character_to_language.get(character_name, 'Japanese')
        if character_name in self.character_to_model:
            self._character_last_used[character_name] = time.monotonic()
            model_map: dict = self.character_to_model[character_name]
            t2s_first_stage_decoder = model_map.get(GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32) or \
                                      model_map.get(GSVModelFile.T2S_FIRST_STAGE_DECODER_FP16)
            t2s_stage_decoder = model_map.get(GSVModelFile.T2S_STAGE_DECODER_FP32) or \
                                model_map.get(GSVModelFile.T2S_STAGE_DECODER_FP16)
            model_dir = self.character_model_paths.get(character_name, '')
            meta = self.character_model_meta.get(character_name, {})

            if GSVModelFile.CFM_DIT in model_map and model_map[GSVModelFile.CFM_DIT] is not None:
                voc_sess = model_map.get(GSVModelFile.VOCODER)
                if voc_sess is None:
                    voc_ver = str(meta.get("vocoder_version") or ("v4" if meta.get("model_type") == "v4" else "v5"))
                    voc_sess = self.load_vocoder(voc_ver)
                return GSVModel(
                    LANGUAGE=language,
                    T2S_ENCODER=model_map[GSVModelFile.T2S_ENCODER_FP32],
                    T2S_FIRST_STAGE_DECODER=t2s_first_stage_decoder,
                    T2S_STAGE_DECODER=t2s_stage_decoder,
                    VITS=None,
                    MODEL_TYPE=str(meta.get("model_type", "v5turbo")),
                    SAMPLE_RATE=int(meta.get("sample_rate", 48000)),
                    REF_ENC=model_map.get(GSVModelFile.V4_REF_ENC),
                    ENCP=model_map.get(GSVModelFile.V4_ENCP),
                    CFM_COND=model_map.get(GSVModelFile.CFM_COND),
                    CFM_DIT=model_map.get(GSVModelFile.CFM_DIT),
                    VOCODER=voc_sess,
                    CFM_CONFIG=dict(meta),
                )

            prompt_encoder_path = os.path.join(model_dir, GSVModelFile.PROMPT_ENCODER) if model_dir else None
            return GSVModel(
                LANGUAGE=language,
                T2S_ENCODER=model_map[GSVModelFile.T2S_ENCODER_FP32],
                T2S_FIRST_STAGE_DECODER=t2s_first_stage_decoder,
                T2S_STAGE_DECODER=t2s_stage_decoder,
                VITS=model_map[GSVModelFile.VITS_FP32],
                PROMPT_ENCODER=model_map.get(GSVModelFile.PROMPT_ENCODER),
                PROMPT_ENCODER_PATH=prompt_encoder_path,
                MODEL_TYPE=str(meta.get("model_type", "v2ProPlus" if model_map.get(GSVModelFile.PROMPT_ENCODER) else "v2")),
                SAMPLE_RATE=32000,
            )
        if character_name in self.character_model_paths:
            model_dir = self.character_model_paths[character_name]
            if self.load_character(character_name, model_dir, language=language):
                return self.get(character_name)
            else:
                self.character_model_paths.pop(character_name, None)
                self.character_to_language.pop(character_name, None)
                self.character_model_meta.pop(character_name, None)
                return None
        return None

    def has_character(self, character_name: str) -> bool:
        character_name = character_name.lower()
        return character_name in self.character_model_paths

    def load_character(
            self,
            character_name: str,
            model_dir: str,
            language: str,
    ) -> bool:
        """
        加载角色模型（支持 V2 / V2Pro / V2ProPlus / V4 / V5dev / V5turbo），
        在内存中通过零拷贝外部初始化器动态转换 FP16 权重并执行 CPU INT8 优化。
        """
        character_name = character_name.lower()
        normalized_model_dir = os.path.normpath(model_dir)
        if character_name in self.character_to_model:
            existing_dir = self.character_model_paths.get(character_name)
            if existing_dir and os.path.normpath(existing_dir) == normalized_model_dir:
                _ = self.character_to_model[character_name]
                self.character_to_language[character_name] = language
                self._character_last_used[character_name] = time.monotonic()
                return True
            del self.character_to_model[character_name]
            self._character_last_used.pop(character_name, None)
            trim_process_memory()

        model_dict: Dict[str, Optional[InferenceSession]] = {}
        is_v4v5 = os.path.exists(os.path.join(model_dir, GSVModelFile.CFM_DIT))

        # 读取 V4/V5 model_config.json（若存在）
        cfg_meta: Dict[str, Any] = {}
        cfg_path = os.path.join(model_dir, GSVModelFile.MODEL_CONFIG)
        if is_v4v5 and os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    cfg_meta = json.load(fh)
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", cfg_path, exc)

        # 定义 ONNX 文件到角色类型及 FP16 Bin 文件的映射关系
        onnx_to_fp16_map = {
            GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32: GSVModelFile.T2S_DECODER_WEIGHT_FP16,
            GSVModelFile.T2S_STAGE_DECODER_FP32: GSVModelFile.T2S_DECODER_WEIGHT_FP16,
            GSVModelFile.VITS_FP32: GSVModelFile.VITS_WEIGHT_FP16,
            GSVModelFile.PROMPT_ENCODER: GSVModelFile.PROMPT_ENCODER_WEIGHT_FP16,
            GSVModelFile.V4_REF_ENC: GSVModelFile.V4_REF_ENC_WEIGHT_FP16,
            GSVModelFile.V4_ENCP: GSVModelFile.V4_ENCP_WEIGHT_FP16,
            GSVModelFile.CFM_COND: GSVModelFile.CFM_COND_WEIGHT_FP16,
            GSVModelFile.CFM_DIT: GSVModelFile.CFM_DIT_WEIGHT_FP16,
            GSVModelFile.VOCODER: GSVModelFile.VOCODER_WEIGHT_FP16,
        }
        onnx_to_role_map = {
            GSVModelFile.T2S_ENCODER_FP32: "encoder",
            GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32: "t2s_first",
            GSVModelFile.T2S_STAGE_DECODER_FP32: "t2s_stage",
            GSVModelFile.VITS_FP32: "vits",
            GSVModelFile.PROMPT_ENCODER: "prompt_encoder",
            GSVModelFile.V4_REF_ENC: "v4_ref_enc",
            GSVModelFile.V4_ENCP: "v4_encp",
            GSVModelFile.CFM_COND: "cfm_cond",
            GSVModelFile.CFM_DIT: "cfm_dit",
            GSVModelFile.VOCODER: "vocoder",
        }

        if is_v4v5:
            model_files_to_load = [
                GSVModelFile.T2S_ENCODER_FP32,
                GSVModelFile.V4_REF_ENC,
                GSVModelFile.V4_ENCP,
                GSVModelFile.CFM_COND,
                GSVModelFile.CFM_DIT,
                GSVModelFile.VOCODER,
                GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32,
                GSVModelFile.T2S_STAGE_DECODER_FP32,
            ]
            optional_files = {GSVModelFile.VOCODER}
        else:
            model_files_to_load = [
                GSVModelFile.T2S_ENCODER_FP32,
                GSVModelFile.VITS_FP32,
                GSVModelFile.PROMPT_ENCODER,
                GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32,
                GSVModelFile.T2S_STAGE_DECODER_FP32,
            ]
            optional_files = {GSVModelFile.PROMPT_ENCODER}

        # 两个 T2S 解码器共享同一份 t2s_shared_fp16.bin：仅打开一次 memmap 并复用量化/转置权重与 OrtValue
        t2s_shared_bin = os.path.join(model_dir, GSVModelFile.T2S_DECODER_WEIGHT_FP16)
        t2s_memmap: Optional[np.ndarray] = open_fp16_memmap(t2s_shared_bin) if os.path.exists(t2s_shared_bin) else None
        t2s_weight_cache: Dict[str, Tuple[np.ndarray, ...]] = {}
        t2s_shared_ort_values: Dict[str, onnxruntime.OrtValue] = {}
        t2s_precision = get_t2s_precision()

        try:
            for model_file in model_files_to_load:
                model_path = os.path.normpath(os.path.join(model_dir, model_file))
                role = onnx_to_role_map.get(model_file, "default")
                sess_options = create_cpu_session_options(role=role)

                if os.path.exists(model_path):
                    fp16_bin_name = onnx_to_fp16_map.get(model_file)
                    fp16_bin_path = os.path.join(model_dir, fp16_bin_name) if fp16_bin_name else None

                    if fp16_bin_path and os.path.exists(fp16_bin_path):
                        is_t2s = role in {"t2s_first", "t2s_stage"}
                        model_dict[model_file] = load_session_with_fp16_conversion(
                            model_path,
                            fp16_bin_path,
                            self.providers,
                            sess_options=sess_options,
                            role=role,
                            fp16_memmap=t2s_memmap if is_t2s else None,
                            shared_weight_cache=t2s_weight_cache if is_t2s else None,
                            t2s_precision=t2s_precision if is_t2s else None,
                            shared_ort_values=t2s_shared_ort_values if is_t2s else None,
                        )
                    else:
                        model_dict[model_file] = onnxruntime.InferenceSession(
                            model_path,
                            providers=self.providers,
                            sess_options=sess_options,
                        )
                elif model_file in optional_files:
                    model_dict[model_file] = None
                else:
                    raise FileNotFoundError(f'文件 {model_path} 不存在！')

            if is_v4v5:
                resolved_type = str(cfg_meta.get("model_type", "v5turbo"))
                meta_record = {
                    "model_type": resolved_type,
                    "sample_rate": int(cfg_meta.get("sample_rate", 48000)),
                    "vocoder_version": str(cfg_meta.get("vocoder_version") or ("v4" if resolved_type == "v4" else "v5")),
                    "use_step_embedding": bool(cfg_meta.get("use_step_embedding", resolved_type == "v4")),
                    "default_sample_steps": int(
                        cfg_meta.get("default_sample_steps", 4 if resolved_type == "v5turbo" else (8 if resolved_type == "v4" else 32))
                    ),
                    "default_cfg_rate": float(cfg_meta.get("default_cfg_rate", 1.30 if resolved_type == "v5dev" else 0.0)),
                    "noise_temperature": float(cfg_meta.get("noise_temperature", 1.0 if resolved_type == "v4" else 0.875)),
                    "dit": cfg_meta.get("dit", {}),
                }
                logger.info(
                    f"Character {character_name.capitalize()} loaded successfully.\n"
                    f"- Model Path: {model_dir}\n"
                    f"- Model Type: {resolved_type} ({meta_record['sample_rate']} Hz)\n"
                    f"- T2S CPU Mode: {t2s_precision} | CFM DiT Mode: {get_cfm_precision()}\n"
                    f"- Memory Profile: {get_memory_profile()}"
                )
            else:
                is_v2pp = model_dict.get(GSVModelFile.PROMPT_ENCODER) is not None
                meta_record = {
                    "model_type": "v2ProPlus" if is_v2pp else "v2",
                    "sample_rate": 32000,
                }
                logger.info(
                    f"Character {character_name.capitalize()} loaded successfully.\n"
                    f"- Model Path: {model_dir}\n"
                    f"- Model Type: {'V2ProPlus' if is_v2pp else 'V2'}\n"
                    f"- T2S CPU Mode: {t2s_precision}\n"
                    f"- Memory Profile: {get_memory_profile()}"
                )

            self.character_to_model[character_name] = model_dict
            self.character_to_language[character_name] = language
            self.character_model_paths[character_name] = model_dir
            self.character_model_meta[character_name] = meta_record
            self._character_last_used[character_name] = time.monotonic()
            for stale_key in list(self._character_last_used.keys()):
                if stale_key not in self.character_to_model:
                    self._character_last_used.pop(stale_key, None)
            return True

        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{model_dir}'.\n"
                f"Details: {e}"
            )
            return False
        finally:
            t2s_weight_cache.clear()
            t2s_shared_ort_values.clear()
            del t2s_memmap
            trim_process_memory()

    def unload_auxiliary_models(
        self,
        *,
        unload_hubert: bool = True,
        unload_sv: bool = True,
        unload_roberta: bool = False,
        unload_vocoders: bool = False,
    ) -> List[str]:
        """Release one-shot/auxiliary shared ONNX sessions to reclaim RSS while keeping cached embeddings."""
        unloaded: List[str] = []
        if unload_hubert and self.cn_hubert is not None:
            self.cn_hubert = None
            self._shared_last_used.pop("hubert", None)
            unloaded.append("cn_hubert")
        if unload_sv and self.speaker_verification_model is not None:
            self.speaker_verification_model = None
            self._shared_last_used.pop("sv", None)
            unloaded.append("speaker_verification")
        if unload_roberta and (self.roberta_model is not None or self.roberta_tokenizer is not None):
            self.roberta_model = None
            self.roberta_tokenizer = None
            self._shared_last_used.pop("roberta", None)
            unloaded.append("roberta")
        if unload_vocoders and self.vocoders:
            for ver in sorted(list(self.vocoders.keys())):
                self.vocoders.pop(ver, None)
                self._shared_last_used.pop(f"vocoder_{ver}", None)
                unloaded.append(f"vocoder_{ver}")
        if unloaded:
            trim_process_memory()
            logger.info("Released auxiliary ONNX sessions to save memory: %s", ", ".join(unloaded))
        return unloaded

    def evict_cached_sessions(
        self,
        *,
        include_characters: bool = True,
        include_shared: bool = True,
    ) -> Dict[str, List[str]]:
        """Evict resident ONNX sessions while preserving registered character paths for transparent reload."""
        evicted_characters: List[str] = []
        if include_characters and self.character_to_model:
            evicted_characters = sorted(self.character_to_model.keys())
            self.character_to_model.clear()
            self._character_last_used.clear()
        evicted_shared: List[str] = []
        if include_shared:
            evicted_shared = self.unload_auxiliary_models(
                unload_hubert=True,
                unload_sv=True,
                unload_roberta=True,
                unload_vocoders=True,
            )
        if evicted_characters or not evicted_shared:
            trim_process_memory()
        return {
            "evicted_characters": evicted_characters,
            "evicted_shared": evicted_shared,
        }

    def evict_idle_models(self, idle_seconds: float, now: Optional[float] = None) -> Dict[str, List[str]]:
        """Evict ONNX sessions that have been idle for >= idle_seconds, preserving reload metadata."""
        if idle_seconds <= 0:
            return {"evicted_characters": [], "evicted_shared": []}
        ts = time.monotonic() if now is None else now
        evicted_characters: List[str] = []
        for char_key in list(self.character_to_model.keys()):
            last = self._character_last_used.get(char_key, 0.0)
            if (ts - last) >= idle_seconds:
                self.character_to_model.pop(char_key, None)
                self._character_last_used.pop(char_key, None)
                evicted_characters.append(char_key)

        unload_hubert = self.cn_hubert is not None and (ts - self._shared_last_used.get("hubert", 0.0)) >= idle_seconds
        unload_sv = (
            self.speaker_verification_model is not None
            and (ts - self._shared_last_used.get("sv", 0.0)) >= idle_seconds
        )
        unload_roberta = (
            self.roberta_model is not None
            and (ts - self._shared_last_used.get("roberta", 0.0)) >= idle_seconds
        )
        evicted_shared = self.unload_auxiliary_models(
            unload_hubert=unload_hubert,
            unload_sv=unload_sv,
            unload_roberta=unload_roberta,
        )
        for ver in sorted(list(self.vocoders.keys())):
            if (ts - self._shared_last_used.get(f"vocoder_{ver}", 0.0)) >= idle_seconds:
                self.vocoders.pop(ver, None)
                self._shared_last_used.pop(f"vocoder_{ver}", None)
                evicted_shared.append(f"vocoder_{ver}")
        if evicted_characters or any(s.startswith("vocoder_") for s in evicted_shared):
            trim_process_memory()
            if evicted_characters:
                logger.info(
                    "Evicted idle character ONNX sessions (reloadable on demand): %s",
                    ", ".join(sorted(evicted_characters)),
                )
        return {
            "evicted_characters": sorted(evicted_characters),
            "evicted_shared": evicted_shared,
        }

    def remove_all_character(self) -> None:
        self.character_to_model.clear()
        self.character_to_language.clear()
        self.character_model_paths.clear()
        self.character_model_meta.clear()
        self._character_last_used.clear()
        trim_process_memory()

    def remove_character(self, character_name: str) -> None:
        character_name = character_name.lower()
        removed_model = self.character_to_model.pop(character_name, None) is not None
        removed_lang = self.character_to_language.pop(character_name, None) is not None
        removed_path = self.character_model_paths.pop(character_name, None) is not None
        self.character_model_meta.pop(character_name, None)
        self._character_last_used.pop(character_name, None)
        if removed_model:
            trim_process_memory()
        if removed_model or removed_lang or removed_path:
            logger.info(f"Character {character_name.capitalize()} removed successfully.")


model_manager: ModelManager = ModelManager()
