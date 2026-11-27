# 请严格遵循导入顺序。
# 1、环境变量。
import os
from os import PathLike

os.environ["HF_HUB_ENABLE_PROGRESS_BAR"] = "1"

# 2、Logging & Warnings。
import logging
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="jieba_fast._compat")
logging.basicConfig(level=logging.INFO, format="%(message)s", datefmt="[%X]")
logger = logging.getLogger(__name__)

# 3、ONNX。
import onnxruntime

onnxruntime.set_default_logger_severity(3)

# 导入剩余库。

from pathlib import Path
import json
import asyncio
from typing import AsyncIterator, Optional, Union, Dict

from .Audio.ReferenceAudio import ReferenceAudio
from .Core.Resources import ensure_exists, Chinese_G2P_DIR, English_G2P_DIR
from .Core.TTSPlayer import tts_player
from .ModelManager import model_manager
from .Utils.Shared import context
from .Utils.Language import normalize_language
from .PredefinedCharacter import download_chara, CHARA_LANG, CHARA_ALIAS_MAP

# A module-level private dictionary to store reference audio configurations.
_reference_audios: Dict[str, dict] = {}
SUPPORTED_AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg', '.aiff', '.aif'}


def check_onnx_model_dir(onnx_model_dir: Union[str, os.PathLike]) -> None:
    """
    Checks if the directory contains the necessary ONNX model files for Genie TTS
    (v2, v2Pro/v2ProPlus, v4, v5dev, or v5turbo).
    Raises a FileNotFoundError with detailed instructions if validation fails.
    """
    model_path = Path(onnx_model_dir)

    # 1. Check if directory exists
    if not model_path.exists() or not model_path.is_dir():
        raise FileNotFoundError(f"The model directory '{onnx_model_dir}' does not exist or is not a directory.")

    # 2. Define required files for v2/v2ProPlus and v4/v5 architectures
    required_v2_files = {
        "t2s_encoder_fp32.bin",
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_shared_fp16.bin",
        "t2s_stage_decoder_fp32.onnx",
        "vits_fp16.bin",
        "vits_fp32.onnx",
    }
    required_v4v5_files = {
        "t2s_encoder_fp32.bin",
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_shared_fp16.bin",
        "t2s_stage_decoder_fp32.onnx",
        "v4_ref_enc_fp32.onnx",
        "v4_ref_enc_fp16.bin",
        "v4_encp_fp32.onnx",
        "v4_encp_fp16.bin",
        "cfm_cond_fp32.onnx",
        "cfm_cond_fp16.bin",
        "cfm_dit_fp32.onnx",
        "cfm_dit_fp16.bin",
        "model_config.json",
    }

    # 3. Get current files in directory
    existing_files = set(f.name for f in model_path.iterdir() if f.is_file())

    # 4. Validate against V4/V5 layout or V2/V2ProPlus layout
    is_v4v5_layout = (
        "cfm_dit_fp32.onnx" in existing_files
        or "v4_encp_fp32.onnx" in existing_files
        or "model_config.json" in existing_files
    )
    if required_v2_files.issubset(existing_files) or required_v4v5_files.issubset(existing_files):
        return

    expected_set = required_v4v5_files if is_v4v5_layout else required_v2_files
    missing = sorted(expected_set - existing_files)

    # Construct detailed error message
    error_msg = (
        f"\n\n[Genie Error] Invalid ONNX model directory: '{model_path}'\n"
        "===============================================================\n"
        f"Missing required files: {', '.join(missing)}\n"
        "A valid model folder must contain one of the following layouts:\n"
        "1. [v2 / v2Pro / v2ProPlus]:\n"
        "   - t2s_encoder_fp32.{onnx,bin}, t2s_first_stage_decoder_fp32.onnx,\n"
        "     t2s_stage_decoder_fp32.onnx, t2s_shared_fp16.bin, vits_fp32.onnx, vits_fp16.bin\n"
        "   - Optional (v2Pro/v2ProPlus): prompt_encoder_fp32.onnx, prompt_encoder_fp16.bin\n"
        "2. [v4 / v5dev / v5turbo]:\n"
        "   - t2s_* files + v4_ref_enc_fp32.onnx/fp16.bin, v4_encp_fp32.onnx/fp16.bin,\n"
        "     cfm_cond_fp32.onnx/fp16.bin, cfm_dit_fp32.onnx/fp16.bin, model_config.json\n"
        "   - Optional bundled vocoder: vocoder_fp32.onnx, vocoder_fp16.bin\n"
        "===============================================================\n"
    )
    raise FileNotFoundError(error_msg)


def load_character(
        character_name: str,
        onnx_model_dir: Union[str, PathLike],
        language: str,
) -> None:
    """
    Loads a character model from an ONNX model directory.

    Args:
        character_name (str): The name to assign to the loaded character.
        onnx_model_dir (str | PathLike): The directory path containing the ONNX model files.
        language (str): The language of the character model.
    """
    check_onnx_model_dir(onnx_model_dir)

    language = normalize_language(language)
    if language not in ['Japanese', 'English', 'Chinese', 'Hybrid-Chinese-English', 'Korean']:
        raise ValueError('Unknown language')

    if language == 'Chinese':
        ensure_exists(Chinese_G2P_DIR, "Chinese_G2P_DIR")
    elif language == 'English':
        ensure_exists(English_G2P_DIR, "English_G2P_DIR")
    elif language == 'Hybrid-Chinese-English':
        ensure_exists(Chinese_G2P_DIR, "Chinese_G2P_DIR")
        ensure_exists(English_G2P_DIR, "English_G2P_DIR")

    model_path: str = os.fspath(onnx_model_dir)
    loaded = model_manager.load_character(
        character_name=character_name,
        model_dir=model_path,
        language=language,
    )
    if not loaded:
        raise RuntimeError(f"Failed to load character '{character_name}' from '{model_path}'.")


def unload_character(
        character_name: str,
) -> None:
    """
    Unloads a previously loaded character model to free up resources.

    Args:
        character_name (str): The name of the character to unload.
    """
    character_key = character_name.lower()
    model_manager.remove_character(
        character_name=character_key,
    )
    _reference_audios.pop(character_key, None)
    if context.current_speaker.lower() == character_key:
        context.current_speaker = ''
        context.current_prompt_audio = None


def set_reference_audio(
        character_name: str,
        audio_path: Union[str, PathLike],
        audio_text: str,
        language: str = None,
) -> None:
    """
    Sets the reference audio for a character to be used for voice cloning.

    This must be called for a character before using 'tts' or 'tts_async'.

    Args:
        character_name (str): The name of the character.
        audio_path (str | PathLike): The file path to the reference audio (e.g., a WAV file).
        audio_text (str): The transcript of the reference audio.
        language (str): The language of the reference audio.
    """
    audio_path: str = os.fspath(audio_path)

    # 检查文件后缀是否支持
    ext = os.path.splitext(audio_path)[1].lower()
    if ext not in SUPPORTED_AUDIO_EXTS:
        msg = (
            f"Audio format '{ext}' is not supported. "
            f"Only the following formats are supported: {sorted(SUPPORTED_AUDIO_EXTS)}"
        )
        logger.error(msg)
        raise ValueError(msg)

    if not os.path.isfile(audio_path):
        msg = f"Reference audio file not found: '{audio_path}'"
        logger.error(msg)
        raise FileNotFoundError(msg)

    character_key = character_name.lower()
    if language is None:
        gsv_model = model_manager.get(character_key)
        if gsv_model:
            language = gsv_model.LANGUAGE
        else:
            raise ValueError('No language specified')
    language = normalize_language(language)
    if language not in ['Japanese', 'English', 'Chinese', 'Hybrid-Chinese-English', 'Korean']:
        raise ValueError('Unknown language')

    prompt_audio = ReferenceAudio(
        prompt_wav=audio_path,
        prompt_text=audio_text,
        language=language,
    )
    _reference_audios[character_key] = {
        'audio_path': audio_path,
        'audio_text': audio_text,
        'language': language,
    }
    context.current_prompt_audio = prompt_audio


async def tts_async(
        character_name: str,
        text: str,
        play: bool = False,
        split_sentence: bool = False,
        save_path: Union[str, PathLike, None] = None,
) -> AsyncIterator[bytes]:
    """
    Asynchronously generates speech from text and yields audio chunks.

    This function returns an async iterator that provides the audio data in
    real-time as it's being generated.

    Args:
        character_name (str): The name of the character to use for synthesis.
        text (str): The text to be synthesized into speech.
        play (bool, optional): If True, plays the audio as it's generated. Defaults to False.
        split_sentence (bool, optional): If True, splits the text into sentences for synthesis. Defaults to False.
        save_path (str | PathLike | None, optional): If provided, saves the generated audio to this file path. Defaults to None.

    Yields:
        bytes: A chunk of the generated audio data.

    Raises:
        ValueError: If 'set_reference_audio' has not been called for the character.
    """
    character_key = character_name.lower()
    if character_key not in _reference_audios:
        raise ValueError("Please call 'set_reference_audio' first to set the reference audio.")

    if save_path:
        save_path = os.fspath(save_path)
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    # 1. 创建 asyncio 队列和获取当前事件循环
    stream_queue: asyncio.Queue[Union[bytes, None]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    # 2. 定义回调函数，用于在线程和 asyncio 之间安全地传递数据
    def tts_chunk_callback(c: Optional[bytes]):
        """This callback is called from the TTS worker thread."""
        loop.call_soon_threadsafe(stream_queue.put_nowait, c)

    # 设置 TTS 上下文
    ref_cfg = _reference_audios[character_key]
    prompt_audio = ReferenceAudio(
        prompt_wav=ref_cfg['audio_path'],
        prompt_text=ref_cfg['audio_text'],
        language=ref_cfg['language'],
    )
    context.current_speaker = character_key
    context.current_prompt_audio = prompt_audio

    # 3. 使用新的回调接口启动 TTS 会话
    tts_player.start_session(
        play=play,
        split=split_sentence,
        save_path=save_path,
        chunk_callback=tts_chunk_callback,
        speaker=character_key,
        prompt_audio=prompt_audio,
    )

    # 馈送文本并通知会话结束
    tts_player.feed(text)
    tts_player.end_session()

    # 4. 从队列中异步读取数据并产生
    while True:
        chunk = await stream_queue.get()
        if chunk is None:
            break
        yield chunk


def tts(
        character_name: str,
        text: str,
        play: bool = False,
        split_sentence: bool = True,
        save_path: Union[str, PathLike, None] = None,
) -> None:
    """
    Synchronously generates speech from text.

    This is a blocking function that will not return until the entire TTS
    process is complete.

    Args:
        character_name (str): The name of the character to use for synthesis.
        text (str): The text to be synthesized into speech.
        play (bool, optional): If True, plays the audio.
        split_sentence (bool, optional): If True, splits the text into sentences for synthesis.
        save_path (str | PathLike | None, optional): If provided, saves the generated audio to this file path. Defaults to None.
    """
    character_key = character_name.lower()
    if character_key not in _reference_audios:
        logger.error("Please call 'set_reference_audio' first to set the reference audio.")
        return

    if save_path:
        save_path = os.fspath(save_path)
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    ref_cfg = _reference_audios[character_key]
    prompt_audio = ReferenceAudio(
        prompt_wav=ref_cfg['audio_path'],
        prompt_text=ref_cfg['audio_text'],
        language=ref_cfg['language'],
    )
    context.current_speaker = character_key
    context.current_prompt_audio = prompt_audio

    tts_player.start_session(
        play=play,
        split=split_sentence,
        save_path=save_path,
        speaker=character_key,
        prompt_audio=prompt_audio,
    )
    tts_player.feed(text)
    tts_player.end_session()
    tts_player.wait_for_tts_completion()


def wait_for_playback_done() -> None:
    """
    Wait until all TTS tasks have finished processing and playback has fully completed.
    """
    tts_player.wait_for_playback_done()


def stop() -> None:
    """
    Stops the currently playing text-to-speech audio.
    """
    tts_player.stop()


def convert_to_onnx(
        torch_ckpt_path: Union[str, PathLike],
        torch_pth_path: Union[str, PathLike],
        output_dir: Union[str, PathLike],
        *,
        model_type: str = "auto",
        verify: bool = True,
        verify_ort: bool = False,
        base_model_path: Optional[Union[str, PathLike]] = None,
        vocoder_pth_path: Optional[Union[str, PathLike]] = None,
) -> Dict:
    """
    Converts GPT-SoVITS checkpoints (v2, v2Pro, v2ProPlus, v4, v5dev, v5turbo) to Genie ONNX format.

    Standard PyTorch ZIP (`.ckpt`/`.pth`) and `.safetensors` checkpoints (including V4/V5 LoRA weights)
    are converted directly in pure Python/NumPy without requiring PyTorch to be installed.
    """
    from .Converter.Converter import convert

    return convert(
        torch_ckpt_path=os.fspath(torch_ckpt_path),
        torch_pth_path=os.fspath(torch_pth_path),
        output_dir=os.fspath(output_dir),
        model_type=model_type,
        verify=verify,
        verify_ort=verify_ort,
        base_model_path=os.fspath(base_model_path) if base_model_path is not None else None,
        vocoder_pth_path=os.fspath(vocoder_pth_path) if vocoder_pth_path is not None else None,
    )


def convert_directory(
        source_dir: Union[str, PathLike],
        output_dir: Union[str, PathLike],
        *,
        ckpt_filter: Optional[str] = None,
        pth_filter: Optional[str] = None,
        recursive: bool = True,
        model_type: str = "auto",
        verify: bool = True,
        verify_ort: bool = False,
        base_model_path: Optional[Union[str, PathLike]] = None,
        vocoder_pth_path: Optional[Union[str, PathLike]] = None,
) -> Dict:
    """Recursively discover `.ckpt` + `.pth` inside `source_dir` (e.g. `s1/` + `s2/`) and convert to Genie ONNX."""
    from .Converter.Converter import convert_directory as _convert_directory

    return _convert_directory(
        source_dir=os.fspath(source_dir),
        output_dir=os.fspath(output_dir),
        ckpt_filter=ckpt_filter,
        pth_filter=pth_filter,
        recursive=recursive,
        model_type=model_type,
        verify=verify,
        verify_ort=verify_ort,
        base_model_path=os.fspath(base_model_path) if base_model_path is not None else None,
        vocoder_pth_path=os.fspath(vocoder_pth_path) if vocoder_pth_path is not None else None,
    )


def convert_from_huggingface(
        repo_id_or_url: str,
        output_dir: Union[str, PathLike],
        *,
        ckpt_filter: Optional[str] = None,
        pth_filter: Optional[str] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        model_type: str = "auto",
        verify: bool = True,
        verify_ort: bool = False,
        verify_checksum: bool = True,
        base_model_path: Optional[Union[str, PathLike]] = None,
        vocoder_pth_path: Optional[Union[str, PathLike]] = None,
) -> Dict:
    """Download a selected `.ckpt` + `.pth` pair from a HuggingFace repo/URL and convert to Genie ONNX."""
    from .Converter.Converter import convert_from_huggingface as _convert_from_hf

    return _convert_from_hf(
        repo_id_or_url=repo_id_or_url,
        output_dir=os.fspath(output_dir),
        ckpt_filter=ckpt_filter,
        pth_filter=pth_filter,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
        model_type=model_type,
        verify=verify,
        verify_ort=verify_ort,
        verify_checksum=verify_checksum,
        base_model_path=os.fspath(base_model_path) if base_model_path is not None else None,
        vocoder_pth_path=os.fspath(vocoder_pth_path) if vocoder_pth_path is not None else None,
    )


def convert_vocoder(
        vocoder_pth_path: Union[str, PathLike],
        output_dir: Union[str, PathLike],
) -> str:
    """Convert a GPT-SoVITS V4/V5 48 kHz HiFi-GAN `vocoder.pth` to Genie ONNX without PyTorch."""
    from .Converter.Converter import convert_vocoder as _convert_vocoder

    return _convert_vocoder(
        vocoder_pth_path=os.fspath(vocoder_pth_path),
        output_dir=os.fspath(output_dir),
    )


def inspect_checkpoint(
        pth_path: Union[str, PathLike],
        ckpt_path: Optional[Union[str, PathLike]] = None,
) -> Dict:
    """Inspect a SoVITS `.pth` (and optional GPT `.ckpt`) architecture without loading weights into RAM."""
    from .Converter.Converter import inspect_checkpoint as _inspect_checkpoint

    return _inspect_checkpoint(
        pth_path=os.fspath(pth_path),
        ckpt_path=os.fspath(ckpt_path) if ckpt_path is not None else None,
    )


def list_hf_checkpoints(
        repo_id_or_url: str,
        *,
        revision: Optional[str] = None,
        token: Optional[str] = None,
) -> Dict:
    """List available `.ckpt`/`.pth` files and candidate pairs in a HuggingFace repository."""
    from .Converter.Converter import list_hf_checkpoints as _list_hf

    return _list_hf(repo_id_or_url=repo_id_or_url, revision=revision, token=token)


def clear_reference_audio_cache() -> None:
    """
    Clears the cache of reference audio data.
    """
    ReferenceAudio.clear_cache()
    context.current_prompt_audio = None


def load_predefined_character(character_name: str) -> None:
    """
    Download and load a predefined character model for TTS inference.
    """
    character_name = character_name.lower().strip()
    if character_name not in CHARA_ALIAS_MAP:
        logger.error(f"No predefined character model found for {character_name}")
        return
    character_name = CHARA_ALIAS_MAP[character_name]

    save_path = download_chara(character_name)
    loaded = model_manager.load_character(
        character_name=character_name,
        model_dir=os.path.join(save_path, 'tts_models'),
        language=CHARA_LANG[character_name],
    )
    if not loaded:
        raise RuntimeError(f"Failed to load predefined character '{character_name}'.")

    with open(os.path.join(save_path, "prompt_wav.json"), "r", encoding="utf-8") as f:
        prompt_wav_dict: Dict[str, Dict[str, str]] = json.load(f)

    audio_text = prompt_wav_dict["Normal"]["text"]
    audio_path = os.path.join(save_path, "prompt_wav", prompt_wav_dict["Normal"]["wav"])
    prompt_audio = ReferenceAudio(
        prompt_wav=audio_path,
        prompt_text=audio_text,
        language=CHARA_LANG[character_name],
    )
    _reference_audios[character_name] = {
        'audio_path': audio_path,
        'audio_text': audio_text,
        'language': CHARA_LANG[character_name],
    }
    context.current_speaker = character_name
    context.current_prompt_audio = prompt_audio
