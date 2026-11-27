from ..Utils.Utils import LRUCacheDict
from ..GetPhonesAndBert import get_phones_and_bert
from ..Audio.Audio import load_audio
from ..Core.ModelOptimizer import (
    get_max_cached_reference_audio,
    should_release_aux_models,
    trim_process_memory,
)
from ..ModelManager import model_manager

from onnxruntime import InferenceSession
import os
import weakref
import numpy as np
import soxr
from typing import Optional, Dict, Tuple


class ReferenceAudio:
    _prompt_cache: Dict[tuple[str, str], 'ReferenceAudio'] = LRUCacheDict(
        capacity=get_max_cached_reference_audio())

    def __new__(cls, prompt_wav: str, prompt_text: str, language: str):
        cache_key = (prompt_wav, language)
        if cache_key in cls._prompt_cache:
            instance = cls._prompt_cache[cache_key]
            # 如果文本或语言与缓存内记录的不同，则更新。
            if instance.text != prompt_text or instance.language != language:
                instance.set_text(prompt_text, language=language)
            return instance

        return super().__new__(cls)

    def __init__(self, prompt_wav: str, prompt_text: str, language: str):
        if hasattr(self, '_initialized'):
            return

        cache_key = (prompt_wav, language)

        # 文本相关。
        self.text: str = prompt_text
        self.language: str = language
        self.phonemes_seq: Optional[np.ndarray] = None
        self.text_bert: Optional[np.ndarray] = None
        self.set_text(prompt_text, language=language)

        # 音频相关。
        audio_32k: Optional[np.ndarray] = load_audio(
            audio_path=prompt_wav,
            target_sampling_rate=32000
        )
        if audio_32k is None or audio_32k.size == 0:
            raise ValueError(f"Failed to load valid reference audio from '{prompt_wav}'.")
        self.audio_32k: Optional[np.ndarray] = audio_32k
        self.audio_16k: np.ndarray = soxr.resample(self.audio_32k, 32000, 16000, quality='hq')

        self.audio_32k = np.expand_dims(self.audio_32k, axis=0)
        self.audio_16k = np.expand_dims(self.audio_16k, axis=0)  # 增加 Batch_Size 维度

        if not model_manager.cn_hubert:
            if not model_manager.load_cn_hubert():
                raise RuntimeError("Failed to load CN_HuBERT model.")
        self.ssl_content: Optional[np.ndarray] = model_manager.cn_hubert.run(
            None, {'input_values': self.audio_16k}
        )[0]
        if should_release_aux_models():
            model_manager.unload_auxiliary_models(unload_hubert=True, unload_sv=False, unload_roberta=False)

        self.global_emb: Optional[np.ndarray] = None
        self.global_emb_advanced: Optional[np.ndarray] = None
        self._global_emb_cache: "weakref.WeakKeyDictionary[InferenceSession, Tuple[np.ndarray, np.ndarray]]" = (
            weakref.WeakKeyDictionary()
        )
        self._last_prompt_encoder_id: Optional[int] = None
        self._v4_ge_cache: "weakref.WeakKeyDictionary[InferenceSession, np.ndarray]" = weakref.WeakKeyDictionary()
        self._mel_v4_norm: Optional[np.ndarray] = None

        self._initialized = True
        # 初始化全部成功后再写入缓存，避免异常留下半初始化的脏对象。
        self.__class__._prompt_cache[cache_key] = self

    def set_text(self, prompt_text: str, language: str) -> None:
        self.text = prompt_text
        self.language = language
        self.phonemes_seq, self.text_bert = get_phones_and_bert(prompt_text, language=language)

    @classmethod
    def clear_cache(cls) -> None:
        """清空 ReferenceAudio 的缓存"""
        cls._prompt_cache.clear()
        trim_process_memory()

    def get_mel_v4_norm(self) -> np.ndarray:
        """Compute and cache normalized 100-band Mel spectrogram for V4/V5 CFM conditioning."""
        if self._mel_v4_norm is None:
            from .MelProcessing import mel_spectrogram_v4, norm_spec

            self._mel_v4_norm = norm_spec(mel_spectrogram_v4(self.audio_32k))
        return self._mel_v4_norm

    def get_v4_ge(self, ref_enc: InferenceSession) -> np.ndarray:
        """Compute and cache V4/V5 speaker style embedding `ge` [1, 512, 1] per ref_enc session."""
        try:
            cached = self._v4_ge_cache.get(ref_enc)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        ge = ref_enc.run(None, {"ref_audio": self.audio_32k})[0]
        try:
            self._v4_ge_cache[ref_enc] = ge
        except TypeError:
            pass
        return ge

    def update_global_emb(self, prompt_encoder: InferenceSession) -> None:
        try:
            cached = self._global_emb_cache.get(prompt_encoder)
        except TypeError:
            cached = (
                (self.global_emb, self.global_emb_advanced)
                if self._last_prompt_encoder_id == id(prompt_encoder) and self.global_emb is not None
                else None
            )

        if cached is not None:
            self.global_emb, self.global_emb_advanced = cached
            return

        if model_manager.load_sv_model():
            sv_emb = model_manager.speaker_verification_model.run(None, {'waveform': self.audio_16k})[0]
            if should_release_aux_models():
                model_manager.unload_auxiliary_models(unload_hubert=False, unload_sv=True, unload_roberta=False)
            global_emb, global_emb_advanced = prompt_encoder.run(None, {
                'ref_audio': self.audio_32k,
                'sv_emb': sv_emb,
            })
            self.global_emb = global_emb
            self.global_emb_advanced = global_emb_advanced
            self._last_prompt_encoder_id = id(prompt_encoder)
            try:
                self._global_emb_cache[prompt_encoder] = (global_emb, global_emb_advanced)
            except TypeError:
                pass
