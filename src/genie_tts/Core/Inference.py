import logging
import os
import threading
import weakref
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort

from ..Audio.MelProcessing import denorm_spec, precompute_dit_rope
from ..Audio.ReferenceAudio import ReferenceAudio
from ..GetPhonesAndBert import get_phones_and_bert

logger = logging.getLogger(__name__)

MAX_T2S_LEN = 1000
MAX_T2S_STEPS = 500
MAX_T2S_RETRIES = 5
EOS_TOKEN = 1024
LEADING_PUNCTUATION = {"。", ".", "!", "！", "?", "？", "…"}

# V4 / V5 CFM chunking constants matching upstream GPT-SoVITS (`TTS.py` & `models_v5.py`)
V4_T_REF = 500
V4_T_CHUNK = 1000
V5_REFERENCE_FRAMES = 500
V5_TOTAL_CHUNK_FRAMES = 1000
V5_MAX_TARGET_CHUNK_FRAMES = 640
V5_ROLLING_TAIL_FRAMES = 32
V5_TEMPERATURE = 0.875

_SESSION_IO_CACHE: "weakref.WeakKeyDictionary[object, Tuple[List[str], List[str]]]" = weakref.WeakKeyDictionary()


def _get_session_io_names(session) -> Tuple[List[str], List[str]]:
    try:
        cached = _SESSION_IO_CACHE.get(session)
        if cached is not None:
            return cached
    except TypeError:
        cached = None

    in_names = [inp.name for inp in session.get_inputs()]
    out_names = [out.name for out in session.get_outputs()] if hasattr(session, "get_outputs") else []
    try:
        _SESSION_IO_CACHE[session] = (in_names, out_names)
    except TypeError:
        pass
    return in_names, out_names


def _supports_ort_value_path(first_stage_decoder, stage_decoder) -> bool:
    return (
        hasattr(ort, "OrtValue")
        and hasattr(first_stage_decoder, "run_with_ort_values")
        and hasattr(stage_decoder, "run_with_ort_values")
        and hasattr(first_stage_decoder, "get_outputs")
        and hasattr(stage_decoder, "get_outputs")
    )


def _is_stop_triggered(stop_condition_tensor) -> bool:
    return bool(np.asarray(stop_condition_tensor).any())


def _truncate_at_eos(tokens: np.ndarray) -> np.ndarray:
    eos_indices = np.where(tokens >= EOS_TOKEN)
    if len(eos_indices[0]) > 0:
        first_eos_index = int(eos_indices[-1][0])
        tokens = tokens[..., :first_eos_index]
    return tokens


class GENIE:
    def __init__(self):
        self.stop_event: threading.Event = threading.Event()

    def tts(
            self,
            text: str,
            prompt_audio: ReferenceAudio,
            encoder: ort.InferenceSession,
            first_stage_decoder: ort.InferenceSession,
            stage_decoder: ort.InferenceSession,
            vocoder: Optional[ort.InferenceSession],
            prompt_encoder: Optional[ort.InferenceSession],
            language: str = 'japanese',
            *,
            gsv_model: Optional[Any] = None,
            sample_steps: Optional[int] = None,
            cfg_rate: Optional[float] = None,
            seed: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        if not text or not text.strip():
            return None

        if text.lstrip()[0] not in LEADING_PUNCTUATION:
            text = '。' + text  # 防止漏第一句。

        text_seq, text_bert = get_phones_and_bert(text, language=language)
        if text_seq.size == 0 or text_seq.shape[-1] == 0:
            logger.warning("Empty phoneme sequence generated for text; skipping synthesis.")
            return None

        is_cfm_v4v5 = gsv_model is not None and getattr(gsv_model, "CFM_DIT", None) is not None
        t2s_res = self.t2s_cpu(
            ref_seq=prompt_audio.phonemes_seq,
            ref_bert=prompt_audio.text_bert,
            text_seq=text_seq,
            text_bert=text_bert,
            ssl_content=prompt_audio.ssl_content,
            encoder=encoder,
            first_stage_decoder=first_stage_decoder,
            stage_decoder=stage_decoder,
            return_prompts=is_cfm_v4v5,
        )

        if is_cfm_v4v5:
            semantic_tokens, prompt_semantic = t2s_res
        else:
            semantic_tokens, prompt_semantic = t2s_res, None

        if semantic_tokens is None:
            return None

        semantic_tokens = _truncate_at_eos(semantic_tokens)
        if semantic_tokens.shape[-1] == 0:
            logger.warning("Empty semantic tokens generated; skipping vocoder synthesis.")
            return None

        if is_cfm_v4v5:
            return self._synthesize_cfm_v4v5(
                gsv_model=gsv_model,
                text_seq=text_seq,
                semantic_tokens=semantic_tokens,
                prompt_audio=prompt_audio,
                prompt_semantic=prompt_semantic,
                sample_steps=sample_steps,
                cfg_rate=cfg_rate,
                seed=seed,
            )

        if prompt_encoder is None:
            return vocoder.run(None, {
                "text_seq": text_seq,
                "pred_semantic": semantic_tokens,
                "ref_audio": prompt_audio.audio_32k
            })[0]
        else:
            # V2ProPlus 新增。
            prompt_audio.update_global_emb(prompt_encoder=prompt_encoder)
            audio_chunk = vocoder.run(None, {
                "text_seq": text_seq,
                "pred_semantic": semantic_tokens,
                "ge": prompt_audio.global_emb,
                "ge_advanced": prompt_audio.global_emb_advanced,
            })[0]
            return audio_chunk

    def _run_cfm_chunk(
        self,
        *,
        cfm_cond: ort.InferenceSession,
        cfm_dit: ort.InferenceSession,
        mu: np.ndarray,
        prompt_mel: np.ndarray,
        steps: int,
        temperature: float,
        cfg_rate: float,
        use_step_embedding: bool,
        dim_head: int,
        rng: np.random.Generator,
        cfg_drop_text: bool = False,
    ) -> Optional[np.ndarray]:
        """Execute one CFM Euler ODE sampling chunk (`[1, mel_dim, T_total] -> [1, mel_dim, T_target]`)."""
        mel_dim = int(prompt_mel.shape[1])
        total_t = int(mu.shape[-1])
        prompt_len = int(prompt_mel.shape[-1])

        prompt_x = np.zeros((1, mel_dim, total_t), dtype=np.float32)
        prompt_x[:, :, :prompt_len] = prompt_mel

        mu_c = np.ascontiguousarray(mu, dtype=np.float32)
        prompt_x_c = np.ascontiguousarray(prompt_x, dtype=np.float32)
        static_cond, static_neg_cond = cfm_cond.run(
            None,
            {
                "prompt_x": prompt_x_c,
                "mu": mu_c,
            },
        )
        if cfg_rate > 1e-5 and cfg_drop_text:
            # V4 drops both audio prompt and text features on the CFG unconditional branch (`cfg_drop_text=True`).
            _, static_neg_cond = cfm_cond.run(
                None,
                {
                    "prompt_x": np.zeros_like(prompt_x_c),
                    "mu": np.zeros_like(mu_c),
                },
            )
        rope_cos, rope_sin = precompute_dit_rope(total_t, dim_head=dim_head)

        x = (rng.standard_normal((1, mel_dim, total_t)).astype(np.float32) * float(temperature))
        x[:, :, :prompt_len] = 0.0

        d = 1.0 / float(max(1, steps))
        dt_arr = np.array([d], dtype=np.float32)

        for j in range(max(1, steps)):
            if self.stop_event.is_set():
                return None
            t_arr = np.array([float(j) * d], dtype=np.float32)
            feed: Dict[str, np.ndarray] = {
                "x": x,
                "static_cond": static_cond,
                "t": t_arr,
                "rope_cos": rope_cos,
                "rope_sin": rope_sin,
            }
            if use_step_embedding:
                feed["dt"] = dt_arr

            v_pred = cfm_dit.run(None, feed)[0]
            if cfg_rate > 1e-5:
                neg_feed = dict(feed)
                neg_feed["static_cond"] = static_neg_cond
                v_neg = cfm_dit.run(None, neg_feed)[0]
                v_pred = v_pred + (v_pred - v_neg) * float(cfg_rate)

            x = x + d * v_pred
            x[:, :, :prompt_len] = 0.0

        return np.ascontiguousarray(x[:, :, prompt_len:], dtype=np.float32)

    def _synthesize_cfm_v4v5(
        self,
        *,
        gsv_model: Any,
        text_seq: np.ndarray,
        semantic_tokens: np.ndarray,
        prompt_audio: ReferenceAudio,
        prompt_semantic: Optional[np.ndarray],
        sample_steps: Optional[int] = None,
        cfg_rate: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Run GPT-SoVITS V4 / V5 (v5dev / v5turbo) enc_p + CFM DiT + 48kHz HiFi-GAN vocoder."""
        if gsv_model.VOCODER is None:
            raise RuntimeError(
                f"48kHz HiFi-GAN vocoder is not loaded for {gsv_model.MODEL_TYPE} model."
            )

        cfg = gsv_model.CFM_CONFIG or {}
        model_type = str(gsv_model.MODEL_TYPE or cfg.get("model_type", "v5turbo")).lower()
        is_v5 = model_type in {"v5dev", "v5turbo"}
        use_step_embedding = bool(cfg.get("use_step_embedding", not is_v5))
        dit_meta = cfg.get("dit") or {}
        dim_head = int(dit_meta.get("dim_head", 64))

        # Resolve sample steps (call arg > env > model default)
        if sample_steps is not None:
            steps = max(1, int(sample_steps))
        else:
            env_steps = os.getenv("GENIE_CFM_STEPS", "").strip()
            steps = (
                max(1, int(env_steps))
                if env_steps.isdigit() and int(env_steps) > 0
                else int(cfg.get("default_sample_steps", 4 if model_type == "v5turbo" else (8 if model_type == "v4" else 32)))
            )

        # Resolve CFG rate (call arg > env > model default)
        if cfg_rate is not None:
            resolved_cfg = max(0.0, float(cfg_rate))
        else:
            env_cfg = os.getenv("GENIE_CFM_CFG_RATE", "").strip()
            try:
                resolved_cfg = max(0.0, float(env_cfg)) if env_cfg else float(cfg.get("default_cfg_rate", 1.30 if model_type == "v5dev" else 0.0))
            except ValueError:
                resolved_cfg = float(cfg.get("default_cfg_rate", 0.0))

        temperature = float(cfg.get("noise_temperature", V5_TEMPERATURE if is_v5 else 1.0))

        # 1. Extract speaker embedding `ge`, prompt features `fea_ref`, and target features `fea_todo`
        ge = prompt_audio.get_v4_ge(gsv_model.REF_ENC)
        if prompt_semantic is None:
            raise RuntimeError("Missing prompt_semantic tokens from T2S encoder for V4/V5 synthesis.")
        prompt_sem_3d = prompt_semantic[:, None, :].astype(np.int64, copy=False)
        fea_ref = gsv_model.ENCP.run(
            None,
            {
                "text_seq": prompt_audio.phonemes_seq.astype(np.int64, copy=False),
                "pred_semantic": prompt_sem_3d,
                "ge": ge,
            },
        )[0]
        fea_todo = gsv_model.ENCP.run(
            None,
            {
                "text_seq": text_seq.astype(np.int64, copy=False),
                "pred_semantic": semantic_tokens.astype(np.int64, copy=False),
                "ge": ge,
            },
        )[0]

        mel2 = prompt_audio.get_mel_v4_norm()
        rng = np.random.default_rng(seed)

        # 2. Chunked CFM sampling matching upstream `models_v5.py` (V5) and `TTS.py` (V4)
        chunks_mel: List[np.ndarray] = []
        if is_v5:
            ref_frames = min(int(mel2.shape[-1]), int(fea_ref.shape[-1]))
            original_mel = mel2[:, :, :ref_frames][:, :, -V5_REFERENCE_FRAMES:]
            original_fea = fea_ref[:, :, :ref_frames][:, :, -V5_REFERENCE_FRAMES:]
            ref_frames = int(original_mel.shape[-1])
            chunk_frames = max(1, min(V5_TOTAL_CHUNK_FRAMES - ref_frames, V5_MAX_TARGET_CHUNK_FRAMES))

            rolling_mel = original_mel
            rolling_fea = original_fea
            target_len = int(fea_todo.shape[-1])

            for chunk_idx, start in enumerate(range(0, target_len, chunk_frames)):
                target = fea_todo[:, :, start : start + chunk_frames]
                if chunk_idx == 0:
                    prompt_m = original_mel
                    prompt_f = original_fea
                else:
                    tail = min(V5_ROLLING_TAIL_FRAMES, ref_frames, int(rolling_mel.shape[-1]), int(rolling_fea.shape[-1]))
                    prefix = ref_frames - tail
                    prompt_m = np.concatenate([original_mel[:, :, :prefix], rolling_mel[:, :, -tail:]], axis=-1)
                    prompt_f = np.concatenate([original_fea[:, :, :prefix], rolling_fea[:, :, -tail:]], axis=-1)

                mu = np.concatenate([prompt_f, target], axis=-1)
                gen_mel = self._run_cfm_chunk(
                    cfm_cond=gsv_model.CFM_COND,
                    cfm_dit=gsv_model.CFM_DIT,
                    mu=mu,
                    prompt_mel=prompt_m,
                    steps=steps,
                    temperature=temperature,
                    cfg_rate=resolved_cfg,
                    use_step_embedding=use_step_embedding,
                    dim_head=dim_head,
                    rng=rng,
                )
                if gen_mel is None:
                    return None
                chunks_mel.append(gen_mel)
                rolling_mel = gen_mel[:, :, -ref_frames:]
                rolling_fea = target[:, :, -ref_frames:]
        else:
            # V4 chunking (`T_ref=500, T_chunk=1000`)
            t_min = min(int(mel2.shape[-1]), int(fea_ref.shape[-1]))
            cur_mel = mel2[:, :, :t_min]
            cur_fea_ref = fea_ref[:, :, :t_min]
            if t_min > V4_T_REF:
                cur_mel = cur_mel[:, :, -V4_T_REF:]
                cur_fea_ref = cur_fea_ref[:, :, -V4_T_REF:]
                t_min = V4_T_REF
            chunk_len = max(1, V4_T_CHUNK - t_min)

            idx = 0
            target_len = int(fea_todo.shape[-1])
            while idx < target_len:
                fea_chunk = fea_todo[:, :, idx : idx + chunk_len]
                idx += chunk_len
                mu = np.concatenate([cur_fea_ref, fea_chunk], axis=-1)
                gen_mel = self._run_cfm_chunk(
                    cfm_cond=gsv_model.CFM_COND,
                    cfm_dit=gsv_model.CFM_DIT,
                    mu=mu,
                    prompt_mel=cur_mel,
                    steps=steps,
                    temperature=temperature,
                    cfg_rate=resolved_cfg,
                    use_step_embedding=use_step_embedding,
                    dim_head=dim_head,
                    rng=rng,
                    cfg_drop_text=True,
                )
                if gen_mel is None:
                    return None
                chunks_mel.append(gen_mel)
                cur_mel = gen_mel[:, :, -t_min:]
                cur_fea_ref = fea_chunk[:, :, -t_min:]

        if not chunks_mel:
            return None

        full_mel = np.concatenate(chunks_mel, axis=-1) if len(chunks_mel) > 1 else chunks_mel[0]
        mel_denorm = denorm_spec(full_mel)
        wav = gsv_model.VOCODER.run(None, {"mel": np.ascontiguousarray(mel_denorm, dtype=np.float32)})[0]
        return np.ascontiguousarray(wav.reshape(-1), dtype=np.float32)

    def _run_t2s_attempt_ort_values(
            self,
            x_ov: ort.OrtValue,
            prompts_ov: ort.OrtValue,
            prompt_len: int,
            first_stage_decoder: ort.InferenceSession,
            stage_decoder: ort.InferenceSession,
            first_out_names: List[str],
            stage_in_names: List[str],
            stage_out_names: List[str],
    ) -> Tuple[Optional[np.ndarray], bool, int, bool]:
        """Execute one T2S decode attempt keeping KV-cache tensors in OrtValue without NumPy copies.

        Returns (y_numpy_or_None, stopped, last_idx, first_stage_eos).
        """
        first_outputs = first_stage_decoder.run_with_ort_values(
            first_out_names, {"x": x_ov, "prompts": prompts_ov}
        )
        y_first = first_outputs[0].numpy()
        if y_first.shape[1] <= prompt_len or int(y_first[0, -1]) >= EOS_TOKEN:
            return None, False, 0, True

        # Keep y, y_emb, and all 48 KV-cache OrtValues directly in C++ memory across steps.
        ov_vals = [first_outputs[0], first_outputs[1], *first_outputs[2:]]
        del first_outputs

        stopped = False
        idx = 0
        for idx in range(0, MAX_T2S_STEPS):
            if self.stop_event.is_set():
                ov_vals.clear()
                return None, False, idx, False
            input_feed = dict(zip(stage_in_names, ov_vals))
            outputs = stage_decoder.run_with_ort_values(stage_out_names, input_feed)
            stop_flag = _is_stop_triggered(outputs[2].numpy())
            ov_vals = [outputs[0], outputs[1], *outputs[3:]]
            del outputs, input_feed
            if stop_flag:
                stopped = True
                break

        result_y = ov_vals[0].numpy()
        ov_vals.clear()
        return result_y, stopped, idx, False

    def t2s_cpu(
            self,
            ref_seq: np.ndarray,
            ref_bert: np.ndarray,
            text_seq: np.ndarray,
            text_bert: np.ndarray,
            ssl_content: np.ndarray,
            encoder: ort.InferenceSession,
            first_stage_decoder: ort.InferenceSession,
            stage_decoder: ort.InferenceSession,
            *,
            return_prompts: bool = False,
    ) -> Union[Optional[np.ndarray], Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        """在CPU上运行T2S模型"""
        # Encoder（确定性计算，只需执行一次）
        x, prompts = encoder.run(
            None,
            {
                "ref_seq": ref_seq,
                "text_seq": text_seq,
                "ref_bert": ref_bert,
                "text_bert": text_bert,
                "ssl_content": ssl_content,
            },
        )
        prompt_len: int = int(prompts.shape[1])
        use_ort_values = _supports_ort_value_path(first_stage_decoder, stage_decoder)

        if use_ort_values:
            _, first_out_names = _get_session_io_names(first_stage_decoder)
            stage_in_names, stage_out_names = _get_session_io_names(stage_decoder)
            x_ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(x))
            prompts_ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(prompts))
        else:
            stage_in_names, _ = _get_session_io_names(stage_decoder)

        best_short_tokens: Optional[np.ndarray] = None

        for attempt in range(MAX_T2S_RETRIES):
            if self.stop_event.is_set():
                return (None, None) if return_prompts else None

            if use_ort_values:
                y, stopped, idx, first_eos = self._run_t2s_attempt_ort_values(
                    x_ov=x_ov,
                    prompts_ov=prompts_ov,
                    prompt_len=prompt_len,
                    first_stage_decoder=first_stage_decoder,
                    stage_decoder=stage_decoder,
                    first_out_names=first_out_names,
                    stage_in_names=stage_in_names,
                    stage_out_names=stage_out_names,
                )
                if first_eos:
                    logger.warning(
                        "First Stage Decoder sampled EOS token on attempt %d/%d; retrying.",
                        attempt + 1,
                        MAX_T2S_RETRIES,
                    )
                    continue
                if y is None:
                    return (None, None) if return_prompts else None
            else:
                # Fallback NumPy path (e.g. unit-test mock sessions without run_with_ort_values)
                y, y_emb, *present_key_values = first_stage_decoder.run(
                    None, {"x": x, "prompts": prompts}
                )

                # 若 First Stage Decoder 首步直接采样出 EOS (>= 1024)，直接重试避免空输出或泄漏参考音
                if y.shape[1] <= prompt_len or int(y[0, -1]) >= EOS_TOKEN:
                    logger.warning(
                        "First Stage Decoder sampled EOS token on attempt %d/%d; retrying.",
                        attempt + 1,
                        MAX_T2S_RETRIES,
                    )
                    continue

                stopped = False
                idx = 0
                for idx in range(0, MAX_T2S_STEPS):
                    if self.stop_event.is_set():
                        return (None, None) if return_prompts else None
                    input_feed = {
                        name: data
                        for name, data in zip(stage_in_names, [y, y_emb, *present_key_values])
                    }
                    outputs = stage_decoder.run(None, input_feed)
                    y, y_emb, stop_condition_tensor, *present_key_values = outputs

                    if _is_stop_triggered(stop_condition_tensor):
                        stopped = True
                        break

            # 严格从 prompt_len 之后截取生成结果，杜绝 idx == 0 时 y[:, -0:] 泄漏参考音频 prompts。
            # 若因 stop_condition_tensor 停止，剔除末尾触发停止的 token。
            generated = y[:, prompt_len:-1] if stopped else y[:, prompt_len:]
            generated = _truncate_at_eos(generated)

            if generated.shape[1] == 0:
                logger.warning(
                    "T2S decoder produced empty semantic tokens on attempt %d/%d; retrying.",
                    attempt + 1,
                    MAX_T2S_RETRIES,
                )
                continue

            # 首步即停止且仅剩 1 个 token (~20ms) 往往是短文本采样抖动导致的模糊/杂音，保留兜底并重试。
            if stopped and idx == 0 and generated.shape[1] < 2 and attempt < MAX_T2S_RETRIES - 1:
                best_short_tokens = generated
                logger.warning(
                    "T2S decoder stopped immediately after 1 token on attempt %d/%d; retrying.",
                    attempt + 1,
                    MAX_T2S_RETRIES,
                )
                continue

            out_tokens = np.expand_dims(generated, axis=0)
            return (out_tokens, prompts) if return_prompts else out_tokens

        if best_short_tokens is not None and best_short_tokens.shape[1] > 0:
            out_tokens = np.expand_dims(best_short_tokens, axis=0)
            return (out_tokens, prompts) if return_prompts else out_tokens

        logger.error("T2S decoder failed to generate non-empty semantic tokens after %d attempts.", MAX_T2S_RETRIES)
        return (None, None) if return_prompts else None


tts_client: GENIE = GENIE()
