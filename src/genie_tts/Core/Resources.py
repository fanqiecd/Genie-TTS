import os
from huggingface_hub import snapshot_download


GENIE_DATA_REPO_ID = "High-Logic/Genie"
ROBERTA_REPO_ID = "litagin/chinese-roberta-wwm-ext-large-onnx"
ROBERTA_DIRNAME = "roberta-wwm-ext-large-onnx"

def _resolve_roberta_download(model_variant: str) -> tuple[str, list[str]]:
    variant = model_variant.lower().strip()
    if variant not in {"fp32", "fp16"}:
        raise ValueError(f"Unsupported roberta model_variant: {model_variant!r}")

    model_file = "model.onnx" if variant == "fp32" else "model_fp16.onnx"
    return model_file, [model_file, "tokenizer.json"]


def _use_symlinks() -> bool:
    return os.getenv("GENIE_NO_SYMLINKS", "").strip().lower() not in {"1", "true", "yes", "y"}


def download_roberta_data(model_variant: str | None = None) -> str:
    """下载仅用于中文韵律修复的可选 Chinese RoBERTa 资源。"""
    resolved_variant = (model_variant or os.getenv("GENIE_ROBERTA_VARIANT", "fp32")).strip().lower()
    model_file, allow_patterns = _resolve_roberta_download(resolved_variant)
    target_dir = os.path.join(GENIE_DATA_DIR, ROBERTA_DIRNAME)

    print(
        f"Downloading Chinese RoBERTa ({resolved_variant}) to {target_dir}. "
        "This may take a while."
    )
    os.makedirs(target_dir, exist_ok=True)
    snapshot_download(
        repo_id=ROBERTA_REPO_ID,
        repo_type="model",
        allow_patterns=allow_patterns,
        local_dir=target_dir,
        local_dir_use_symlinks=_use_symlinks(),
    )
    print(f"Chinese RoBERTa downloaded successfully: {os.path.join(target_dir, model_file)}")
    return target_dir


def download_genie_data() -> None:
    # 保持原来的 GenieData 下载行为不变，同时兼容自定义 GENIE_DATA_DIR（例如 Docker 挂载卷）
    # 以及通过 GENIE_DOWNLOAD_ROBERTA=0 跳过可选的 Chinese RoBERTa 资源。
    print(f"🚀 Starting download Genie-TTS resources… This may take a few moments. ⏳")
    norm_data_dir = os.path.normpath(os.path.abspath(GENIE_DATA_DIR))
    if os.path.basename(norm_data_dir) == "GenieData":
        local_root = os.path.dirname(norm_data_dir)
    else:
        local_root = norm_data_dir
    os.makedirs(local_root, exist_ok=True)
    snapshot_download(
        repo_id=GENIE_DATA_REPO_ID,
        repo_type="model",
        allow_patterns="GenieData/*",
        local_dir=local_root,
        local_dir_use_symlinks=_use_symlinks(),
    )
    if os.path.basename(norm_data_dir) != "GenieData":
        nested_dir = os.path.join(local_root, "GenieData")
        if os.path.isdir(nested_dir):
            import shutil
            for entry in os.listdir(nested_dir):
                src_path = os.path.join(nested_dir, entry)
                dst_path = os.path.join(norm_data_dir, entry)
                if not os.path.exists(dst_path):
                    shutil.move(src_path, dst_path)
            shutil.rmtree(nested_dir, ignore_errors=True)

    # 在这里顺带下载 Chinese RoBERTa（默认开启，可通过 GENIE_DOWNLOAD_ROBERTA=0 关闭），
    # 确保走内置资源下载流程的用户也能拿到中文韵律修复所需的资源。
    if os.getenv("GENIE_DOWNLOAD_ROBERTA", "1").strip().lower() not in {"0", "false", "no", "n"}:
        download_roberta_data()
    print("✅ Genie-TTS resources downloaded successfully.")


def ensure_exists(path: str, name: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required directory or file '{name}' was not found at: {path}\n"
            f"Please download the pretrained models and place them under './GenieData', "
            f"or set the environment variable GENIE_DATA_DIR to the correct directory."
        )


"""
文件结构与项目 Midori 同步。
"""

GENIE_DATA_DIR: str = os.getenv(
    "GENIE_DATA_DIR",
    "./GenieData"
)

"""
Japanese_G2P_DIR: str = os.getenv(
    "Japanese_G2P_DIR",
    f"{GENIE_DATA_DIR}/G2P/JapaneseG2P"
)
"""

English_G2P_DIR: str = os.getenv(
    "English_G2P_DIR",
    f"{GENIE_DATA_DIR}/G2P/EnglishG2P"
)

Chinese_G2P_DIR: str = os.getenv(
    "Chinese_G2P_DIR",
    f"{GENIE_DATA_DIR}/G2P/ChineseG2P"
)

HUBERT_MODEL_DIR: str = os.getenv(
    "HUBERT_MODEL_DIR",
    f"{GENIE_DATA_DIR}/chinese-hubert-base"
)

SV_MODEL: str = os.getenv(
    "SV_MODEL",
    f"{GENIE_DATA_DIR}/speaker_encoder.onnx"
)

ROBERTA_MODEL_DIR: str = os.getenv(
    "ROBERTA_MODEL_DIR",
    f"{GENIE_DATA_DIR}/RoBERTa"
)

VOCODER_MODELS_DIR: str = os.getenv(
    "VOCODER_MODELS_DIR",
    f"{GENIE_DATA_DIR}/Vocoders"
)


def ensure_vocoder_onnx(version: str = "v5") -> tuple[str, str]:
    """Locate or lazily download+convert the shared 48kHz HiFi-GAN vocoder for V4 or V5."""
    canon = "v4" if version.strip().lower() == "v4" else "v5"
    target_dir = os.path.join(VOCODER_MODELS_DIR, canon)
    onnx_path = os.path.join(target_dir, "vocoder_fp32.onnx")
    bin_path = os.path.join(target_dir, "vocoder_fp16.bin")
    if os.path.isfile(onnx_path) and os.path.isfile(bin_path):
        return onnx_path, bin_path

    env_pth = os.getenv(f"GENIE_{canon.upper()}_VOCODER_PTH", "").strip()
    if env_pth and os.path.isfile(env_pth):
        pth_path = env_pth
    else:
        from huggingface_hub import hf_hub_download

        rel_file = f"gsv-{canon}-pretrained/vocoder.pth"
        print(f"Downloading shared 48kHz HiFi-GAN vocoder ({canon}) from lj1995/GPT-SoVITS/{rel_file}...")
        pth_path = hf_hub_download(repo_id="lj1995/GPT-SoVITS", filename=rel_file, repo_type="model")

    from ..Converter.v4.Converter import convert_vocoder

    convert_vocoder(pth_path, target_dir)
    return onnx_path, bin_path

if not os.path.exists(GENIE_DATA_DIR) or not os.path.exists(HUBERT_MODEL_DIR) or not os.path.exists(SV_MODEL):
    auto_download = os.getenv("GENIE_AUTO_DOWNLOAD", "").strip().lower()
    if auto_download in {"1", "true", "yes", "y"}:
        download_genie_data()
    else:
        print("⚠️ GenieData folder not found or incomplete.")
        try:
            choice = input("Would you like to download it automatically from HuggingFace? (y/N): ").strip().lower()
        except EOFError:
            choice = "n"
        if choice == "y":
            download_genie_data()

# ---- Run directory checks ----
ensure_exists(HUBERT_MODEL_DIR, "HUBERT_MODEL_DIR")
ensure_exists(SV_MODEL, "SV_MODEL")
# 注意：这里故意不把 RoBERTa 资源设为强依赖检查，
# 因为它只服务于中文韵律路径，应当保持为可选资源。
# ensure_exists(ROBERTA_MODEL_DIR, "ROBERTA_MODEL_DIR")
