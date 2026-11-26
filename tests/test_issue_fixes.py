import gc
import os
import sys
import tempfile
import threading
import time
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import pickle

# Prepare dummy GenieData BEFORE importing genie_tts so Resources.py checks pass cleanly.
_TEST_GENIE_DATA = tempfile.mkdtemp(prefix="genie_test_data_")
os.makedirs(os.path.join(_TEST_GENIE_DATA, "chinese-hubert-base"), exist_ok=True)
_CHINESE_G2P_DIR = os.path.join(_TEST_GENIE_DATA, "G2P", "ChineseG2P")
os.makedirs(_CHINESE_G2P_DIR, exist_ok=True)
with open(os.path.join(_TEST_GENIE_DATA, "speaker_encoder.onnx"), "wb") as _f:
    _f.write(b"")
with open(os.path.join(_CHINESE_G2P_DIR, "opencpop-strict.txt"), "w", encoding="utf-8") as _f:
    _f.write(
        "\n".join(
            [
                "en\tEE en",
                "yi\ty i",
                "ding\td ing",
                "hao\th ao",
                "de\td e",
                "wo\tw o",
                "zhi\tzh ir",
                "dao\td ao",
                "quan\tq van",
                "shen\tsh en",
                "guan\tg uan",
                "zhu\tzh u",
                "ni\tn i",
                "bu\tb u",
                "er\tEE er",
                "pan\tp an",
                "a\tAA a",
                "zen\tz en",
                "me\tm e",
                "le\tl e",
                "hen\th en",
                "ta\tt a",
                "shi\tsh ir",
                "jie\tj ie",
                "dian\td ian",
                "ce\tc e",
            ]
        )
    )
with open(os.path.join(_CHINESE_G2P_DIR, "polyphonic.pickle"), "wb") as _f:
    pickle.dump({}, _f)
os.environ["GENIE_DATA_DIR"] = _TEST_GENIE_DATA

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from genie_tts import Internal, Server  # noqa: E402
from genie_tts.Audio.ReferenceAudio import ReferenceAudio  # noqa: E402
from genie_tts.Core.Inference import EOS_TOKEN, GENIE  # noqa: E402
from genie_tts.Core.TTSPlayer import TTSPlayer  # noqa: E402
from genie_tts.G2P.Chinese.ChineseG2P import ChineseG2P  # noqa: E402
from genie_tts.G2P.Chinese.Erhua import ErhuaProcessor  # noqa: E402
from genie_tts.G2P.Chinese.Normalization.text_normlization import TextNormalizer  # noqa: E402
from genie_tts.G2P.Chinese.ToneSandhi import ToneSandhi  # noqa: E402
from genie_tts.G2P.SymbolsV2 import symbols_v2  # noqa: E402
from genie_tts.GetPhonesAndBert import _expand_roberta_output, get_phones_and_bert  # noqa: E402
from genie_tts.ModelManager import GSVModel, GSVModelFile, ModelManager, model_manager  # noqa: E402
from genie_tts.Utils.Shared import context  # noqa: E402
from genie_tts.Utils.TextSplitter import TextSplitter  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for fake ONNX sessions
# ---------------------------------------------------------------------------

class _FakeInput:
    def __init__(self, name: str):
        self.name = name


class _FakeEncoder:
    def __init__(self, prompts: np.ndarray):
        self.prompts = prompts
        self.calls = 0

    def run(self, _outputs, _inputs):
        self.calls += 1
        x = np.zeros((1, 4, 8), dtype=np.float32)
        return x, self.prompts.copy()


class _FakeFirstStageDecoder:
    def __init__(self, first_tokens):
        self.first_tokens = list(first_tokens)
        self.calls = 0

    def run(self, _outputs, inputs):
        token = self.first_tokens[min(self.calls, len(self.first_tokens) - 1)]
        self.calls += 1
        prompts = inputs["prompts"]
        y = np.concatenate([prompts, np.array([[token]], dtype=np.int64)], axis=1)
        y_emb = np.zeros((1, y.shape[1], 8), dtype=np.float32)
        return y, y_emb, np.zeros((1,), dtype=np.float32)


class _FakeStageDecoder:
    """
    sequences: list of per-attempt step lists; each step is (next_token, stop_flag).
    """
    def __init__(self, sequences):
        self.sequences = [list(seq) for seq in sequences]
        self.attempt_idx = -1
        self.step_idx = 0
        self.last_prompt_len = None

    def get_inputs(self):
        return [_FakeInput("iy"), _FakeInput("iy_emb"), _FakeInput("past_k_layer_0")]

    def run(self, _outputs, inputs):
        y = inputs["iy"]
        # Detect a new attempt when sequence length resets to prompt_len + 1
        if self.last_prompt_len is None or y.shape[1] == self.last_prompt_len:
            self.attempt_idx += 1
            self.step_idx = 0
            self.last_prompt_len = y.shape[1]
        seq = self.sequences[min(self.attempt_idx, len(self.sequences) - 1)]
        token, stop = seq[min(self.step_idx, len(seq) - 1)]
        self.step_idx += 1
        new_y = np.concatenate([y, np.array([[token]], dtype=np.int64)], axis=1)
        new_emb = np.zeros((1, new_y.shape[1], 8), dtype=np.float32)
        stop_tensor = np.array([stop], dtype=bool)
        return new_y, new_emb, stop_tensor, np.zeros((1,), dtype=np.float32)


class _FakeVocoder:
    def __init__(self):
        self.received_semantics = []

    def run(self, _outputs, inputs):
        self.received_semantics.append(inputs["pred_semantic"].copy())
        return [np.ones((1, 1600), dtype=np.float32) * 0.25]


# ===========================================================================
# 1. Reference Audio Leak & Early EOS / Stop Condition Tests
#    Issues #58, #62, #29, #33, #48, #14, #15, #35, #72
# ===========================================================================

class TestReferenceAudioLeakAndT2S:
    def test_first_stage_eos_retries_and_never_leaks_prompts(self):
        prompts = np.array([[901, 902, 903, 904]], dtype=np.int64)
        enc = _FakeEncoder(prompts)
        # First 2 attempts emit EOS (1024), 3rd emits valid token 11
        first = _FakeFirstStageDecoder([EOS_TOKEN, EOS_TOKEN, 11])
        stage = _FakeStageDecoder([
            [(22, False), (33, False), (EOS_TOKEN, True)],
        ])

        engine = GENIE()
        tokens = engine.t2s_cpu(
            ref_seq=np.array([[1, 2]], dtype=np.int64),
            ref_bert=np.zeros((2, 1024), dtype=np.float32),
            text_seq=np.array([[3, 4]], dtype=np.int64),
            text_bert=np.zeros((2, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 4), dtype=np.float32),
            encoder=enc,
            first_stage_decoder=first,
            stage_decoder=stage,
        )

        assert enc.calls == 1
        assert first.calls == 3
        assert tokens is not None
        assert tokens.shape == (1, 1, 3)
        assert tokens.tolist() == [[[11, 22, 33]]]
        # Ensure zero reference prompt tokens leaked
        assert not any(tok in prompts.flatten().tolist() for tok in tokens.flatten().tolist())

    def test_idx0_stop_retries_and_never_leaks_prompts(self):
        prompts = np.array([[801, 802, 803, 804, 805]], dtype=np.int64)
        enc = _FakeEncoder(prompts)
        # Attempt 1: first_stage outputs 55, stage stops immediately at idx=0 (t_1=1024)
        # Attempt 2: normal multi-token generation
        first = _FakeFirstStageDecoder([55, 77])
        stage = _FakeStageDecoder([
            [(EOS_TOKEN, True)],
            [(88, False), (99, False), (EOS_TOKEN, True)],
        ])

        engine = GENIE()
        tokens = engine.t2s_cpu(
            ref_seq=np.array([[1]], dtype=np.int64),
            ref_bert=np.zeros((1, 1024), dtype=np.float32),
            text_seq=np.array([[2]], dtype=np.int64),
            text_bert=np.zeros((1, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 5), dtype=np.float32),
            encoder=enc,
            first_stage_decoder=first,
            stage_decoder=stage,
        )

        assert tokens is not None
        assert tokens.tolist() == [[[77, 88, 99]]]

    def test_idx0_stop_all_attempts_returns_single_generated_token_never_prompts(self):
        prompts = np.array([[701, 702, 703, 704]], dtype=np.int64)
        enc = _FakeEncoder(prompts)
        first = _FakeFirstStageDecoder([55])
        stage = _FakeStageDecoder([[(EOS_TOKEN, True)]])

        engine = GENIE()
        tokens = engine.t2s_cpu(
            ref_seq=np.array([[1]], dtype=np.int64),
            ref_bert=np.zeros((1, 1024), dtype=np.float32),
            text_seq=np.array([[2]], dtype=np.int64),
            text_bert=np.zeros((1, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 4), dtype=np.float32),
            encoder=enc,
            first_stage_decoder=first,
            stage_decoder=stage,
        )

        assert tokens is not None
        assert tokens.tolist() == [[[55]]]

    def test_all_eos_returns_none_and_tts_skips_vocoder(self, monkeypatch):
        prompts = np.array([[601, 602, 603]], dtype=np.int64)
        enc = _FakeEncoder(prompts)
        first = _FakeFirstStageDecoder([EOS_TOKEN])
        stage = _FakeStageDecoder([[(EOS_TOKEN, True)]])
        vocoder = _FakeVocoder()

        monkeypatch.setattr(
            "genie_tts.Core.Inference.get_phones_and_bert",
            lambda text, language: (np.array([[1, 2]], dtype=np.int64), np.zeros((2, 1024), dtype=np.float32)),
        )
        fake_prompt = SimpleNamespace(
            phonemes_seq=np.array([[1, 2]], dtype=np.int64),
            text_bert=np.zeros((2, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 3), dtype=np.float32),
            audio_32k=np.zeros((1, 3200), dtype=np.float32),
        )

        engine = GENIE()
        audio = engine.tts(
            text="好",
            prompt_audio=fake_prompt,
            encoder=enc,
            first_stage_decoder=first,
            stage_decoder=stage,
            vocoder=vocoder,
            prompt_encoder=None,
            language="Chinese",
        )

        assert audio is None
        assert len(vocoder.received_semantics) == 0

    def test_stop_event_aborts_cleanly_without_type_error(self, monkeypatch):
        prompts = np.array([[501, 502]], dtype=np.int64)
        enc = _FakeEncoder(prompts)
        first = _FakeFirstStageDecoder([10])
        stage = _FakeStageDecoder([[(20, False), (30, False)]])
        vocoder = _FakeVocoder()

        monkeypatch.setattr(
            "genie_tts.Core.Inference.get_phones_and_bert",
            lambda text, language: (np.array([[1, 2]], dtype=np.int64), np.zeros((2, 1024), dtype=np.float32)),
        )
        fake_prompt = SimpleNamespace(
            phonemes_seq=np.array([[1, 2]], dtype=np.int64),
            text_bert=np.zeros((2, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 2), dtype=np.float32),
            audio_32k=np.zeros((1, 3200), dtype=np.float32),
        )

        engine = GENIE()
        engine.stop_event.set()
        audio = engine.tts(
            text="你好",
            prompt_audio=fake_prompt,
            encoder=enc,
            first_stage_decoder=first,
            stage_decoder=stage,
            vocoder=vocoder,
            prompt_encoder=None,
            language="Chinese",
        )
        assert audio is None
        assert len(vocoder.received_semantics) == 0

    def test_tts_empty_text_and_no_double_leading_period(self, monkeypatch):
        seen_texts = []

        def fake_gpb(text, language):
            seen_texts.append(text)
            return np.array([[1, 2]], dtype=np.int64), np.zeros((2, 1024), dtype=np.float32)

        monkeypatch.setattr("genie_tts.Core.Inference.get_phones_and_bert", fake_gpb)

        engine = GENIE()
        prompts = np.array([[100, 101]], dtype=np.int64)
        fake_prompt = SimpleNamespace(
            phonemes_seq=np.array([[1]], dtype=np.int64),
            text_bert=np.zeros((1, 1024), dtype=np.float32),
            ssl_content=np.zeros((1, 768, 2), dtype=np.float32),
            audio_32k=np.zeros((1, 3200), dtype=np.float32),
        )

        assert engine.tts("   ", fake_prompt, _FakeEncoder(prompts), _FakeFirstStageDecoder([1]), _FakeStageDecoder([[(2, True)]]), _FakeVocoder(), None) is None
        assert seen_texts == []

        engine.tts(
            "。你好",
            fake_prompt,
            _FakeEncoder(prompts),
            _FakeFirstStageDecoder([10]),
            _FakeStageDecoder([[(20, False), (EOS_TOKEN, True)]]),
            _FakeVocoder(),
            None,
            language="Chinese",
        )
        assert seen_texts == ["。你好"]


# ===========================================================================
# 2. Companion Dictionary Leaks, Cache Poisoning & Model Lifecycle Tests
# ===========================================================================

class TestCompanionDictLeakAndCacheLifecycle:
    def _populate_fake_model(self, mm: ModelManager, name: str, model_dir: str, lang: str):
        key = name.lower()
        mm.character_to_model[key] = {
            GSVModelFile.T2S_ENCODER_FP32: MagicMock(),
            GSVModelFile.T2S_FIRST_STAGE_DECODER_FP32: MagicMock(),
            GSVModelFile.T2S_STAGE_DECODER_FP32: MagicMock(),
            GSVModelFile.VITS_FP32: MagicMock(),
            GSVModelFile.PROMPT_ENCODER: None,
        }
        mm.character_to_language[key] = lang
        mm.character_model_paths[key] = model_dir

    def test_remove_character_cleans_all_companion_dicts_and_prevents_resurrection(self):
        mm = ModelManager()
        self._populate_fake_model(mm, "Alice", "/models/alice", "Japanese")

        assert mm.has_character("Alice")
        mm.remove_character("Alice")

        assert "alice" not in mm.character_to_model
        assert "alice" not in mm.character_to_language
        assert "alice" not in mm.character_model_paths
        assert not mm.has_character("Alice")
        assert mm.get("Alice") is None

    def test_remove_evicted_character_cleans_companion_dicts(self, monkeypatch):
        monkeypatch.setenv("Max_Cached_Character_Models", "1")
        mm = ModelManager()
        self._populate_fake_model(mm, "CharA", "/models/a", "Chinese")
        self._populate_fake_model(mm, "CharB", "/models/b", "English")

        # CharA was evicted from LRU character_to_model, but still in companion dicts
        assert "chara" not in mm.character_to_model
        assert "chara" in mm.character_model_paths
        assert "chara" in mm.character_to_language

        mm.remove_character("CharA")
        assert "chara" not in mm.character_model_paths
        assert "chara" not in mm.character_to_language
        assert not mm.has_character("CharA")

    def test_remove_all_character_clears_all_companion_dicts(self):
        mm = ModelManager()
        self._populate_fake_model(mm, "A", "/models/a", "Chinese")
        self._populate_fake_model(mm, "B", "/models/b", "Japanese")

        mm.remove_all_character()
        assert len(mm.character_to_model) == 0
        assert len(mm.character_to_language) == 0
        assert len(mm.character_model_paths) == 0

    def test_get_reload_failure_cleans_both_companion_dicts(self):
        mm = ModelManager()
        mm.character_model_paths["ghost"] = "/nonexistent/path"
        mm.character_to_language["ghost"] = "Chinese"

        assert mm.get("ghost") is None
        assert "ghost" not in mm.character_model_paths
        assert "ghost" not in mm.character_to_language

    def test_load_character_updates_language_for_same_dir_and_reloads_for_new_dir(self, monkeypatch):
        mm = ModelManager()
        self._populate_fake_model(mm, "Mika", "/models/mika_v1", "Japanese")

        # Same path, different language -> should update language immediately
        assert mm.load_character("Mika", "/models/mika_v1", "Chinese") is True
        assert mm.character_to_language["mika"] == "Chinese"
        assert mm.get("Mika").LANGUAGE == "Chinese"

        # Different path -> should evict old model and attempt reload from new dir (fails on missing path)
        assert mm.load_character("Mika", "/models/mika_v2_missing", "English") is False
        assert "mika" not in mm.character_to_model

    def test_unload_character_cleans_reference_audios_and_context_case_insensitively(self):
        Internal._reference_audios.clear()
        model_manager.remove_all_character()
        self._populate_fake_model(model_manager, "Mika", "/models/mika", "Japanese")
        Internal._reference_audios["mika"] = {
            "audio_path": "fake.wav",
            "audio_text": "hello",
            "language": "Japanese",
        }
        context.current_speaker = "Mika"
        context.current_prompt_audio = MagicMock()

        # Server shares the exact same _reference_audios dict as Internal
        assert Server._reference_audios is Internal._reference_audios

        Internal.unload_character("MIKA")

        assert "mika" not in Internal._reference_audios
        assert "mika" not in model_manager.character_to_model
        assert "mika" not in model_manager.character_to_language
        assert "mika" not in model_manager.character_model_paths
        assert context.current_speaker == ""
        assert context.current_prompt_audio is None

    def test_internal_load_character_failure_raises_runtime_error(self, tmp_path, monkeypatch):
        # Create all required filenames so check_onnx_model_dir passes, then mock load failure
        for fname in [
            "t2s_encoder_fp32.bin",
            "t2s_encoder_fp32.onnx",
            "t2s_first_stage_decoder_fp32.onnx",
            "t2s_shared_fp16.bin",
            "t2s_stage_decoder_fp32.onnx",
            "vits_fp16.bin",
            "vits_fp32.onnx",
        ]:
            (tmp_path / fname).write_bytes(b"")

        monkeypatch.setattr(model_manager, "load_character", lambda **kwargs: False)
        with pytest.raises(RuntimeError, match="Failed to load character"):
            Internal.load_character("broken", tmp_path, "Japanese")

    def test_reference_audio_init_failure_does_not_poison_cache(self, monkeypatch):
        ReferenceAudio.clear_cache()
        monkeypatch.setattr(
            "genie_tts.Audio.ReferenceAudio.get_phones_and_bert",
            lambda text, language: (np.array([[1]], dtype=np.int64), np.zeros((1, 1024), dtype=np.float32)),
        )
        monkeypatch.setattr("genie_tts.Audio.ReferenceAudio.load_audio", lambda audio_path, target_sampling_rate: None)

        with pytest.raises(ValueError, match="Failed to load valid reference audio"):
            ReferenceAudio("bad.wav", "hello", "Japanese")

        # Must NOT remain in cache
        assert ("bad.wav", "Japanese") not in ReferenceAudio._prompt_cache

    def test_reference_audio_global_emb_isolated_per_prompt_encoder_and_gc_safe(self, monkeypatch):
        ReferenceAudio.clear_cache()
        monkeypatch.setattr(
            "genie_tts.Audio.ReferenceAudio.get_phones_and_bert",
            lambda text, language: (np.array([[1]], dtype=np.int64), np.zeros((1, 1024), dtype=np.float32)),
        )
        monkeypatch.setattr(
            "genie_tts.Audio.ReferenceAudio.load_audio",
            lambda audio_path, target_sampling_rate: np.zeros(3200, dtype=np.float32),
        )
        fake_hubert = MagicMock()
        fake_hubert.run.return_value = [np.zeros((1, 768, 4), dtype=np.float32)]
        monkeypatch.setattr(model_manager, "cn_hubert", fake_hubert)

        fake_sv = MagicMock()
        fake_sv.run.return_value = [np.zeros((1, 20480), dtype=np.float32)]
        monkeypatch.setattr(model_manager, "speaker_verification_model", fake_sv)
        monkeypatch.setattr(model_manager, "load_sv_model", lambda: True)

        class _FakePromptEncoder:
            def __init__(self, tag: float):
                self.tag = tag
                self.calls = 0

            def run(self, _out, _inp):
                self.calls += 1
                return np.full((1, 4, 1), self.tag, dtype=np.float32), np.full((1, 4, 1), self.tag + 1.0, dtype=np.float32)

        enc_a = _FakePromptEncoder(1.0)
        enc_b = _FakePromptEncoder(2.0)

        ref = ReferenceAudio("shared.wav", "hello", "Japanese")
        ref.update_global_emb(enc_a)
        assert float(ref.global_emb[0, 0, 0]) == 1.0
        assert enc_a.calls == 1

        # Second call with same encoder hits cache
        ref.update_global_emb(enc_a)
        assert enc_a.calls == 1

        # Different character's prompt_encoder must compute its OWN embedding!
        ref.update_global_emb(enc_b)
        assert float(ref.global_emb[0, 0, 0]) == 2.0
        assert enc_b.calls == 1

        # Switching back to enc_a hits cache without recomputing
        ref.update_global_emb(enc_a)
        assert float(ref.global_emb[0, 0, 0]) == 1.0
        assert enc_a.calls == 1

        # WeakKeyDictionary drops enc_b when garbage-collected
        del enc_b
        gc.collect()
        assert len(ref._global_emb_cache) == 1

    def test_set_reference_audio_supports_mp3_and_validates_errors(self, tmp_path):
        assert ".mp3" in Internal.SUPPORTED_AUDIO_EXTS

        bad_ext = tmp_path / "note.txt"
        bad_ext.write_text("hi", encoding="utf-8")
        with pytest.raises(ValueError, match="not supported"):
            Internal.set_reference_audio("mika", bad_ext, "hi", "Japanese")

        missing_mp3 = tmp_path / "missing.mp3"
        with pytest.raises(FileNotFoundError, match="not found"):
            Internal.set_reference_audio("mika", missing_mp3, "hi", "Japanese")


# ===========================================================================
# 3. Chinese Punctuation / ToneSandhi / G2P & Text Processing Tests
#    Issue #73 + Chinese punctuation IndexError + Normalization + English REP_MAP
# ===========================================================================

class TestChinesePunctuationAndG2P:
    def _build_chinese_g2p(self, monkeypatch):
        """Construct ChineseG2P without external GenieData files."""
        monkeypatch.setattr(ChineseG2P, "load_opencpop_dict", lambda self: self.pinyin_to_symbol_map.update({
            "en": "EE en",
            "yi": "y i",
            "ding": "d ing",
            "hao": "h ao",
            "de": "d e",
            "wo": "w o",
            "zhi": "zh ir",
            "dao": "d ao",
            "quan": "q van",
            "shen": "sh en",
            "guan": "g uan",
            "zhu": "zh u",
            "ni": "n i",
            "bu": "b u",
            "er": "EE er",
            "pan": "p an",
            "a": "AA a",
            "zen": "z en",
            "me": "m e",
            "le": "l e",
            "hen": "h en",
            "ta": "t a",
            "shi": "sh ir",
            "jie": "j ie",
            "er2": "EE er",
            "dian": "d ian",
        }))
        monkeypatch.setattr(
            "genie_tts.G2P.Chinese.ChineseG2P.correct_pronunciation",
            lambda word, word_pinyins: word_pinyins,
        )
        return ChineseG2P()

    @pytest.mark.parametrize("text", [
        "嗯，一定。",
        "嗯，好的。",
        "嗯，我知道的。",
        "嗯，全神贯注。",
        "嗯！你好。",
        "嗯？怎么了？",
        "嗯……",
        "嗯。",
        "嗯",
        "呣，一定。",
        "好嗯好",
        "嗯好",
        "嗯儿",
        "不嗯",
        "一嗯",
        "不。",
        "一。",
        "。",
        "，",
        "……",
        "——",
        "！",
        "？",
        "；",
        "：",
        "、",
        "「你好」",
        "《测试》",
        "你好……世界！",
        "你好——世界！",
        "。嗯，一定。",
        "   ",
        "",
    ])
    def test_chinese_g2p_no_index_error_and_word2ph_invariants(self, monkeypatch, text):
        g2p = self._build_chinese_g2p(monkeypatch)
        norm_text, phones, phone_ids, word2ph = g2p.process(text)

        assert len(phones) == len(phone_ids)
        assert sum(word2ph) == len(phones)
        assert all(ph in symbols_v2 for ph in phones)

    def test_tone_sandhi_empty_strings_and_mismatches_never_crash(self):
        ts = ToneSandhi()
        assert ts._all_tone_three([]) is False
        assert ts._all_tone_three([""]) is False
        assert ts._all_tone_three(["i3", ""]) is False
        assert ts._all_tone_three(["i3", "ao3"]) is True

        # Empty finals / mismatched lengths
        assert ts._bu_sandhi("不嗯", ["u4", ""]) == ["u4", ""]
        assert ts._yi_sandhi("一嗯", ["i1", ""]) == ["i4", ""]
        assert ts._yi_sandhi("一…", ["i1", "…"]) == ["i1", "…"]
        assert ts._three_sandhi("好嗯好", ["ao3", "", "ao3"]) == ["ao3", "", "ao3"]
        assert ts._neural_sandhi("", "", []) == []
        assert ts._neural_sandhi("你好", "n", ["i3"]) == ["i3"]
        assert ts._split_word("") == ["", ""]

        # Issue #73 direct reproduction
        seg = ts.pre_merge_for_modify([("嗯", "e"), (",", "x"), ("一定", "d"), (".", "x")])
        assert len(seg) >= 1

    def test_erhua_mismatched_lengths_and_empty_final_safe(self):
        erhua = ErhuaProcessor()
        # Previously raised IndexError when len(finals) > len(word)
        assert erhua.merge_erhua(["a", "b"], ["a1", "er1"], "儿", "n") == (["a", "b"], ["a1", "er1"])
        # Empty preceding final before '儿'
        assert erhua.merge_erhua(["n", ""], ["", "er2"], "嗯儿", "n") == (["n", ""], ["", "er2"])

    def test_chinese_normalization_temperature_and_time_range(self):
        tn = TextNormalizer()
        assert tn.normalize_sentence("20摄氏度") == "二十摄氏度"
        assert tn.normalize_sentence("-3°C") == "零下三度"
        assert tn.normalize_sentence("8:00-12:30") == "八点至十二点半"
        assert tn.normalize_sentence("8:30-12:15") == "八点半至十二点十五分"

    def test_english_rep_map_fixes_chinese_and_curly_punctuation(self):
        # Test REP_MAP and REP_MAP_PATTERN directly from EnglishG2P.py without external model files
        import ast
        import re
        from pathlib import Path

        src = Path(__file__).resolve().parents[1] / "src" / "genie_tts" / "G2P" / "English" / "EnglishG2P.py"
        code = src.read_text(encoding="utf-8")
        tree = ast.parse(code)
        ns = {"re": re}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(n in {"REP_MAP", "REP_MAP_PATTERN"} for n in names):
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(src), "exec"), ns)
        rep_map = ns["REP_MAP"]
        rep_pat = ns["REP_MAP_PATTERN"]
        replaced = rep_pat.sub(lambda x: rep_map[x.group()], "don’t; hello：world，test！“ok”")
        assert replaced == "don't, hello,world,test!'ok'"

    def test_issue73_repro_get_phones_and_bert_with_and_without_roberta(self, monkeypatch):
        # Exact minimal repro from GitHub Issue #73
        monkeypatch.setattr(model_manager, "load_roberta_model", lambda: False)
        phones_1, bert_1 = get_phones_and_bert("嗯，一定。", language="Chinese")
        phones_2, bert_2 = get_phones_and_bert("嗯，好的。", language="Chinese")
        assert phones_1.shape[1] > 0 and bert_1.shape == (phones_1.shape[1], 1024)
        assert phones_2.shape[1] > 0 and bert_2.shape == (phones_2.shape[1], 1024)

        # Also verify RoBERTa expansion stays aligned even when a character has unknown pinyin (word2ph=0)
        fake_tokenizer = MagicMock()
        fake_tokenizer.encode.side_effect = lambda s: SimpleNamespace(
            ids=[101] + [1] * len(s) + [102],
            attention_mask=[1] * (len(s) + 2),
        )
        fake_roberta = MagicMock()
        fake_roberta.get_inputs.return_value = [_FakeInput("input_ids"), _FakeInput("attention_mask")]
        fake_roberta.run.side_effect = lambda _out, inp: [
            np.ones((1, inp["input_ids"].shape[1], 1024), dtype=np.float32)
        ]
        monkeypatch.setattr(model_manager, "roberta_tokenizer", fake_tokenizer)
        monkeypatch.setattr(model_manager, "roberta_model", fake_roberta)
        monkeypatch.setattr(model_manager, "load_roberta_model", lambda: True)

        phones_r, bert_r = get_phones_and_bert("嗯，一定。测试！", language="Chinese")
        assert phones_r.shape[1] > 0
        assert bert_r.shape == (phones_r.shape[1], 1024)

        # Punctuation-only text that yields 0 phones must not crash RoBERTa path
        phones_empty, bert_empty = get_phones_and_bert("「」", language="Chinese")
        assert phones_empty.shape == (1, 0)
        assert bert_empty.shape == (0, 1024)

    def test_hybrid_empty_text_and_roberta_empty_phones_safe(self, monkeypatch):
        phones, bert = get_phones_and_bert("   ", language="Hybrid-Chinese-English")
        assert phones.shape == (1, 0)
        assert bert.shape == (0, 1024)

        expanded = _expand_roberta_output(np.zeros((2, 1024), dtype=np.float32), [], 0)
        assert expanded.shape == (0, 1024)

    def test_text_splitter_em_dash_is_punctuation(self):
        splitter = TextSplitter()
        assert splitter.get_effective_len("你好——") == 4
        assert splitter.get_effective_len("——") == 0


# ===========================================================================
# 4. TTSPlayer & FastAPI Server Tests (Issues #26, #24, #46, #20)
# ===========================================================================

class TestTTSPlayerAndServer:
    def test_tts_player_sentence_error_does_not_terminate_async_stream_early(self, monkeypatch):
        player = TTSPlayer()
        fake_model = GSVModel(
            LANGUAGE="Japanese",
            T2S_ENCODER=MagicMock(),
            T2S_FIRST_STAGE_DECODER=MagicMock(),
            T2S_STAGE_DECODER=MagicMock(),
            VITS=MagicMock(),
        )
        monkeypatch.setattr("genie_tts.Core.TTSPlayer.model_manager.get", lambda name: fake_model)

        call_count = {"n": 0}

        def fake_tts(**kwargs):
            call_count["n"] += 1
            if kwargs["text"] == "bad_sentence":
                raise RuntimeError("transient error on sentence 1")
            return np.full((1, 800), 0.1 * call_count["n"], dtype=np.float32)

        monkeypatch.setattr("genie_tts.Core.TTSPlayer.tts_client.tts", fake_tts)

        received = []
        player.start_session(
            play=False,
            split=False,
            chunk_callback=received.append,
            speaker="mika",
            prompt_audio=MagicMock(),
        )
        player.feed("bad_sentence")
        player.feed("good_sentence_1")
        player.feed("good_sentence_2")
        player.end_session()
        player.wait_for_tts_completion()
        player.stop()

        # Expect 2 valid byte chunks followed by exactly ONE trailing None
        assert len(received) == 3
        assert isinstance(received[0], bytes) and len(received[0]) == 800 * 2
        assert isinstance(received[1], bytes) and len(received[1]) == 800 * 2
        assert received[2] is None

    def test_tts_player_save_session_audio_handles_variable_2d_chunks(self, tmp_path):
        player = TTSPlayer()
        out_wav = tmp_path / "merged.wav"
        player._current_save_path = str(out_wav)
        player._session_audio_chunks = [
            np.zeros((1, 1600), dtype=np.float32),
            np.zeros((1, 2400), dtype=np.float32),
        ]
        player._save_session_audio()

        assert out_wav.is_file()
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getnframes() == 4000
            assert wf.getframerate() == 32000

    def test_server_run_tts_in_background_does_not_hang_on_error(self, monkeypatch):
        monkeypatch.setattr(
            "genie_tts.Server.ReferenceAudio",
            MagicMock(side_effect=RuntimeError("boom before session start")),
        )
        chunks = []
        Server.run_tts_in_background(
            character_name="mika",
            text="hello",
            split_sentence=False,
            save_path=None,
            chunk_callback=chunks.append,
            ref_config={"audio_path": "x.wav", "audio_text": "hi", "language": "Japanese"},
        )
        assert chunks == [None]

    def test_server_endpoints_unload_and_per_request_ref_concurrency(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        Internal._reference_audios.clear()
        model_manager.remove_all_character()

        wav_a = tmp_path / "a.wav"
        wav_b = tmp_path / "b.mp3"
        wav_a.write_bytes(b"RIFF")
        wav_b.write_bytes(b"ID3")

        # Mock ReferenceAudio & TTSPlayer for fast isolated server test
        used_refs = []
        active_sessions = {"current": 0, "max_concurrent": 0}

        class _FakeRef:
            def __init__(self, prompt_wav, prompt_text, language):
                self.wav = prompt_wav
                self.text = prompt_text
                self.language = language

        def fake_start_session(play, split, save_path, chunk_callback, speaker=None, prompt_audio=None):
            active_sessions["current"] += 1
            active_sessions["max_concurrent"] = max(active_sessions["max_concurrent"], active_sessions["current"])
            used_refs.append((speaker, prompt_audio.wav, prompt_audio.text))
            time.sleep(0.05)
            chunk_callback(b"\x00\x01" * 10)
            chunk_callback(None)
            active_sessions["current"] -= 1

        monkeypatch.setattr("genie_tts.Server.ReferenceAudio", _FakeRef)
        monkeypatch.setattr("genie_tts.Internal.ReferenceAudio", _FakeRef)
        monkeypatch.setattr("genie_tts.Server.tts_player.start_session", fake_start_session)
        monkeypatch.setattr("genie_tts.Server.tts_player.feed", lambda text: None)
        monkeypatch.setattr("genie_tts.Server.tts_player.end_session", lambda: None)
        monkeypatch.setattr("genie_tts.Server.tts_player.wait_for_tts_completion", lambda: None)

        client = TestClient(Server.app)

        # Unsupported extension -> 400
        bad = tmp_path / "bad.txt"
        bad.write_text("x", encoding="utf-8")
        r = client.post("/set_reference_audio", json={
            "character_name": "Mika",
            "audio_path": str(bad),
            "audio_text": "hi",
            "language": "jp",
        })
        assert r.status_code == 400

        # Valid mp3 -> 200 and stored under lowercased key
        r = client.post("/set_reference_audio", json={
            "character_name": "Mika",
            "audio_path": str(wav_b),
            "audio_text": "hi mp3",
            "language": "jp",
        })
        assert r.status_code == 200
        assert "mika" in Internal._reference_audios

        # Concurrent /tts requests with per-request reference audio serialize cleanly
        results = []
        def call_tts(ref_path, ref_text):
            resp = client.post("/tts", json={
                "character_name": "Mika",
                "text": "hello",
                "reference_audio_path": str(ref_path),
                "reference_audio_text": ref_text,
                "reference_audio_language": "jp",
            })
            results.append((resp.status_code, resp.content))

        t1 = threading.Thread(target=call_tts, args=(wav_a, "text A"))
        t2 = threading.Thread(target=call_tts, args=(wav_b, "text B"))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(results) == 2
        assert all(code == 200 and len(body) == 20 for code, body in results)
        assert active_sessions["max_concurrent"] == 1
        assert {r[2] for r in used_refs} == {"text A", "text B"}

        # /unload_character cleans shared _reference_audios
        r = client.post("/unload_character", json={"character_name": "Mika"})
        assert r.status_code == 200
        assert "mika" not in Internal._reference_audios
