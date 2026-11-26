"""
不再新建 .bin 文件。
修改后内存: 6448 MB
修改前内存: 5952 MB
"""

import gc
import logging
import os
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

import numpy as np
import onnx
import onnxruntime
from onnxruntime import InferenceSession
from tokenizers import Tokenizer

from .Core.Resources import (HUBERT_MODEL_DIR, SV_MODEL, ROBERTA_MODEL_DIR)
from .Core.ModelOptimizer import (
    create_cpu_session_options,
    fold_vits_weight_norm_proto,
    get_t2s_precision,
    inject_fp16_external_data_memmap,
    open_fp16_memmap,
    optimize_t2s_decoder_proto,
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
    VITS: InferenceSession
    PROMPT_ENCODER: Optional[InferenceSession] = None
    PROMPT_ENCODER_PATH: Optional[str] = None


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
) -> InferenceSession:
    """
    读取 ONNX 和 FP16 权重文件，通过 memmap 流式转换并在内存中执行 CPU 图优化/量化，
    注入权重后直接创建 InferenceSession，不产生临时文件。
    """
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX Model not found: {onnx_path}")
    if fp16_memmap is None and not os.path.exists(fp16_bin_path):
        raise FileNotFoundError(f"FP16 Weight file not found: {fp16_bin_path}")

    if sess_options is None:
        sess_options = create_cpu_session_options(role=role)

    model_proto = onnx.load(onnx_path, load_external_data=False)
    fp16_arr = fp16_memmap if fp16_memmap is not None else open_fp16_memmap(fp16_bin_path)

    if role == "t2s_stage":
        model_proto, _ = optimize_t2s_decoder_proto(
            model_proto,
            fp16_arr=fp16_arr,
            is_stage=True,
            precision=t2s_precision,
            shared_weight_cache=shared_weight_cache,
        )
    elif role == "t2s_first":
        model_proto, _ = optimize_t2s_decoder_proto(
            model_proto,
            fp16_arr=fp16_arr,
            is_stage=False,
            precision=t2s_precision,
            shared_weight_cache=shared_weight_cache,
        )
    elif role == "vits":
        model_proto, _ = fold_vits_weight_norm_proto(model_proto, fp16_arr=fp16_arr)
    else:
        inject_fp16_external_data_memmap(model_proto, fp16_arr)

    try:
        serialized = model_proto.SerializeToString()
        del model_proto
        session = InferenceSession(
            serialized,
            providers=providers,
            sess_options=sess_options
        )
        return session
    except Exception as e:
        logger.error(f"Failed to load in-memory model {os.path.basename(onnx_path)}: {e}")
        raise e


class ModelManager:
    def __init__(self):
        capacity_str = os.getenv('Max_Cached_Character_Models', '3')
        self.character_to_model: Dict[str, Dict[str, Optional[InferenceSession]]] = LRUCacheDict(
            capacity=int(capacity_str)
        )
        self.character_to_language: Dict[str, str] = {}
        self.character_model_paths: Dict[str, str] = {}
        self.providers = ["CPUExecutionProvider"]

        self.cn_hubert: Optional[InferenceSession] = None
        self.speaker_verification_model: Optional[InferenceSession] = None
        self.roberta_model: Optional[InferenceSession] = None
        self.roberta_tokenizer: Optional[Tokenizer] = None

    def load_roberta_model(self) -> bool:
        # 将原来的“固定路径加载”替换为“先解析资源路径再加载”。
        # 这样历史本地目录布局和 Hugging Face ONNX 布局都能正常工作。
        if self.roberta_model is not None and self.roberta_tokenizer is not None:
            return True

        model_path, tokenizer_path = resolve_roberta_assets()
        if not model_path or not tokenizer_path:
            logger.warning(
                "RoBERTa assets not found. Looked under: %s",
                ", ".join(candidate_roberta_dirs()),
            )
            return False

        try:
            self.roberta_model = onnxruntime.InferenceSession(
                model_path,
                providers=self.providers,
                sess_options=create_cpu_session_options(role="roberta"),
            )
            self.roberta_tokenizer = Tokenizer.from_file(tokenizer_path)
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
            return True
        try:
            self.speaker_verification_model = onnxruntime.InferenceSession(
                model_path,
                providers=self.providers,
                sess_options=create_cpu_session_options(role="sv"),
            )
            logger.info(f"Successfully loaded Speaker Verification model.")
            return True
        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{SV_MODEL}'.\n"
                f"Details: {e}"
            )
        return False

    def load_cn_hubert(self, model_path: str = GSVModelFile.HUBERT_MODEL) -> bool:
        if self.cn_hubert is not None:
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
            logger.info("Successfully loaded CN_HuBERT model.")
            return True
        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{GSVModelFile.HUBERT_MODEL}'.\n"
                f"Details: {e}"
            )
        return False

    def get(self, character_name: str) -> Optional[GSVModel]:
        character_name = character_name.lower()
        language = self.character_to_language.get(character_name, 'Japanese')
        if character_name in self.character_to_model:
            model_map: dict = self.character_to_model[character_name]
            # 简化获取逻辑
            t2s_first_stage_decoder = model_map.get(GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32) or \
                                      model_map.get(GSVModelFile.T2S_FIRST_STAGE_DECODER_FP16)
            t2s_stage_decoder = model_map.get(GSVModelFile.T2S_STAGE_DECODER_FP32) or \
                                model_map.get(GSVModelFile.T2S_STAGE_DECODER_FP16)
            model_dir = self.character_model_paths.get(character_name, '')
            prompt_encoder_path = os.path.join(model_dir, GSVModelFile.PROMPT_ENCODER) if model_dir else None

            return GSVModel(
                LANGUAGE=language,
                T2S_ENCODER=model_map[GSVModelFile.T2S_ENCODER_FP32],
                T2S_FIRST_STAGE_DECODER=t2s_first_stage_decoder,
                T2S_STAGE_DECODER=t2s_stage_decoder,
                VITS=model_map[GSVModelFile.VITS_FP32],
                PROMPT_ENCODER=model_map[GSVModelFile.PROMPT_ENCODER],
                PROMPT_ENCODER_PATH=prompt_encoder_path,
            )
        if character_name in self.character_model_paths:
            model_dir = self.character_model_paths[character_name]
            if self.load_character(character_name, model_dir, language=language):
                return self.get(character_name)
            else:
                self.character_model_paths.pop(character_name, None)
                self.character_to_language.pop(character_name, None)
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
        加载角色模型，如果需要，在内存中动态转换 FP16 权重。
        """
        character_name = character_name.lower()
        normalized_model_dir = os.path.normpath(model_dir)
        if character_name in self.character_to_model:
            existing_dir = self.character_model_paths.get(character_name)
            if existing_dir and os.path.normpath(existing_dir) == normalized_model_dir:
                _ = self.character_to_model[character_name]
                self.character_to_language[character_name] = language
                return True
            del self.character_to_model[character_name]
            gc.collect()

        model_dict: Dict[str, Optional[InferenceSession]] = {}

        # 定义 ONNX 文件到角色类型及 FP16 Bin 文件的映射关系
        onnx_to_fp16_map = {
            GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32: GSVModelFile.T2S_DECODER_WEIGHT_FP16,
            GSVModelFile.T2S_STAGE_DECODER_FP32: GSVModelFile.T2S_DECODER_WEIGHT_FP16,
            GSVModelFile.VITS_FP32: GSVModelFile.VITS_WEIGHT_FP16,
            GSVModelFile.PROMPT_ENCODER: GSVModelFile.PROMPT_ENCODER_WEIGHT_FP16
        }
        onnx_to_role_map = {
            GSVModelFile.T2S_ENCODER_FP32: "encoder",
            GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32: "t2s_first",
            GSVModelFile.T2S_STAGE_DECODER_FP32: "t2s_stage",
            GSVModelFile.VITS_FP32: "vits",
            GSVModelFile.PROMPT_ENCODER: "prompt_encoder",
        }

        # 确定需要加载的模型列表
        model_files_to_load = [
            GSVModelFile.T2S_ENCODER_FP32,
            GSVModelFile.VITS_FP32,
            GSVModelFile.PROMPT_ENCODER,
            GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32,
            GSVModelFile.T2S_STAGE_DECODER_FP32,
        ]

        # 两个 T2S 解码器共享同一份 t2s_shared_fp16.bin：仅打开一次 memmap 并复用量化/转置权重
        t2s_shared_bin = os.path.join(model_dir, GSVModelFile.T2S_DECODER_WEIGHT_FP16)
        t2s_memmap: Optional[np.ndarray] = open_fp16_memmap(t2s_shared_bin) if os.path.exists(t2s_shared_bin) else None
        t2s_weight_cache: Dict[str, Tuple[np.ndarray, ...]] = {}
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
                        )
                    else:
                        model_dict[model_file] = onnxruntime.InferenceSession(
                            model_path,
                            providers=self.providers,
                            sess_options=sess_options,
                        )
                elif model_file == GSVModelFile.PROMPT_ENCODER:
                    model_dict[model_file] = None
                else:
                    raise FileNotFoundError(f'文件 {model_path} 不存在！')

            # 日志信息
            is_v2pp = model_dict[GSVModelFile.PROMPT_ENCODER] is not None
            logger.info(
                f"Character {character_name.capitalize()} loaded successfully.\n"
                f"- Model Path: {model_dir}\n"
                f"- Model Type: {'V2ProPlus' if is_v2pp else 'V2'}\n"
                f"- T2S CPU Mode: {t2s_precision}"
            )

            self.character_to_model[character_name] = model_dict
            self.character_to_language[character_name] = language
            self.character_model_paths[character_name] = model_dir
            return True

        except Exception as e:
            logger.error(
                f"Error: Failed to load ONNX model '{model_dir}'.\n"
                f"Details: {e}"
            )
            return False
        finally:
            t2s_weight_cache.clear()
            del t2s_memmap

    def remove_all_character(self) -> None:
        self.character_to_model.clear()
        self.character_to_language.clear()
        self.character_model_paths.clear()
        gc.collect()

    def remove_character(self, character_name: str) -> None:
        character_name = character_name.lower()
        removed_model = self.character_to_model.pop(character_name, None) is not None
        removed_lang = self.character_to_language.pop(character_name, None) is not None
        removed_path = self.character_model_paths.pop(character_name, None) is not None
        if removed_model:
            gc.collect()
        if removed_model or removed_lang or removed_path:
            logger.info(f"Character {character_name.capitalize()} removed successfully.")


model_manager: ModelManager = ModelManager()
