from huggingface_hub import snapshot_download
import os
from typing import Dict

CHARA_LANG: Dict[str, str] = {
    'mika': 'Japanese',
    'feibi': 'Chinese',
    'thirtyseven': 'English',
}
CHARA_ALIAS_MAP: Dict[str, str] = {
    "mika": "mika",
    "misono mika": "mika",
    "圣园未花": "mika",
    "未花": "mika",
    "みその みか": "mika",
    "feibi": "feibi",
    "菲比": "feibi",
    "37": "thirtyseven",
    "thirtyseven": "thirtyseven",
}


def download_chara(chara: str, version: str = "v2ProPlus") -> str:
    base_dir = os.getenv("GENIE_CHARACTER_MODELS_DIR", "CharacterModels")
    norm_base = os.path.normpath(os.path.abspath(base_dir))
    local_dir = os.path.join(norm_base, version, chara)
    if os.path.exists(local_dir):
        print(f"✔ Model for '{chara}' already exists locally. Skipping download.")
        return local_dir

    use_symlinks = os.getenv("GENIE_NO_SYMLINKS", "").strip().lower() not in {"1", "true", "yes", "y"}
    print(f"🚀 Starting download of model for character '{chara}'. This may take a few moments... ⏳")
    remote_path = f"CharacterModels/{version}/{chara}/*"

    if os.path.basename(norm_base) == "CharacterModels":
        local_root = os.path.dirname(norm_base)
    else:
        local_root = norm_base
    os.makedirs(local_root, exist_ok=True)

    snapshot_download(
        repo_id="High-Logic/Genie",
        repo_type="model",
        allow_patterns=remote_path,
        local_dir=local_root,
        local_dir_use_symlinks=use_symlinks,
    )
    if os.path.basename(norm_base) != "CharacterModels":
        nested = os.path.join(local_root, "CharacterModels", version, chara)
        if os.path.isdir(nested) and not os.path.exists(local_dir):
            import shutil
            os.makedirs(os.path.dirname(local_dir), exist_ok=True)
            shutil.move(nested, local_dir)
            shutil.rmtree(os.path.join(local_root, "CharacterModels"), ignore_errors=True)

    print(f"🎉 All model files for '{chara}' have been downloaded to '{os.path.abspath(local_dir)}' 📂")
    return local_dir
