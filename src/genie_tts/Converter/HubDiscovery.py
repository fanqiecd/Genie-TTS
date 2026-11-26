"""HuggingFace repository & recursive local directory discovery for GPT-SoVITS checkpoints.

Handles complex multi-epoch / multi-character repository layouts such as
``https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus`` (``all-characters/s1/*.ckpt`` +
``all-characters/s2/*.pth`` + ``SHA256SUMS``), standard ``GPT_weights*/`` + ``SoVITS_weights*/``
layouts, and flat character folders.
"""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import hashlib
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from huggingface_hub import HfApi, hf_hub_download

logger = logging.getLogger(__name__)

_EPOCH_RE = re.compile(r"(?:^|[^a-zA-Z0-9])(?:e|epoch)[_\-]?(\d+)(?:$|[^a-zA-Z0-9])", flags=re.IGNORECASE)
_FALLBACK_EPOCH_RE = re.compile(r"e(\d+)", flags=re.IGNORECASE)
_STEP_RE = re.compile(r"(?:^|[^a-zA-Z0-9])(?:s|step)[_\-]?(\d+)(?:$|[^a-zA-Z0-9])", flags=re.IGNORECASE)

_GPT_DIR_HINTS = ("s1", "gpt", "t2s", "gpt_weights", "gpt_weights_v2", "gpt_weights_v2pro", "gpt_weights_v2proplus")
_SOVITS_DIR_HINTS = ("s2", "sovits", "vits", "sovits_weights", "sovits_weights_v2", "sovits_weights_v2pro", "sovits_weights_v2proplus")
_CHECKSUM_FILENAMES = ("sha256sums", "sha256sums.txt", "checksums.txt", "sha256.txt")


@dataclass(frozen=True)
class HFSource:
    repo_id: str
    revision: Optional[str] = None
    subpath: Optional[str] = None


def extract_epoch_and_step(path: str) -> Tuple[int, int]:
    """Extract ``(epoch, step)`` from checkpoint filenames such as ``foo-e14.ckpt`` or ``bar_e8_s12712.pth``."""
    name = os.path.basename(path)
    m = _EPOCH_RE.search(name) or _FALLBACK_EPOCH_RE.search(name)
    epoch = int(m.group(1)) if m else 0
    ms = _STEP_RE.search(name)
    step = int(ms.group(1)) if ms else 0
    return epoch, step


def _logical_group(rel_path: str) -> str:
    """Normalize a checkpoint path to its logical group (collapsing trailing `s1`/`s2`/`GPT_weights*`/`SoVITS_weights*`)."""
    norm = rel_path.replace("\\", "/").strip("/")
    parent = os.path.dirname(norm)
    if not parent:
        return ""
    parts = parent.split("/")
    last = parts[-1].lower()
    if last in _GPT_DIR_HINTS or last in _SOVITS_DIR_HINTS or last.startswith(("gpt_weights", "sovits_weights")):
        parts = parts[:-1]
    return "/".join(parts)


def _matches_filter(path: str, flt: Optional[str]) -> bool:
    if not flt:
        return True
    norm = path.replace("\\", "/")
    base = os.path.basename(norm)
    f = flt.strip().replace("\\", "/")
    if not f:
        return True
    # Support exact match, glob pattern, or case-insensitive substring
    if norm.lower() == f.lower() or base.lower() == f.lower():
        return True
    if any(ch in f for ch in ("*", "?", "[")):
        return fnmatch.fnmatch(norm.lower(), f.lower()) or fnmatch.fnmatch(base.lower(), f.lower())
    return f.lower() in norm.lower()


def _classify_checkpoint_files(paths: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split a list of file paths into `(ckpt_files, pth_files)` including `.safetensors` classified by path/name."""
    ckpts: List[str] = []
    pths: List[str] = []
    for p in paths:
        low = p.replace("\\", "/").lower()
        if low.endswith(".ckpt"):
            ckpts.append(p)
        elif low.endswith(".pth"):
            pths.append(p)
        elif low.endswith(".safetensors"):
            parts = [seg for seg in low.split("/")[:-1]]
            base = os.path.basename(low)
            if any(h in parts for h in _GPT_DIR_HINTS) or any(k in base for k in ("s1", "gpt", "t2s")):
                ckpts.append(p)
            elif any(h in parts for h in _SOVITS_DIR_HINTS) or any(k in base for k in ("s2", "sovits", "vits")):
                pths.append(p)
    return sorted(ckpts), sorted(pths)


def select_checkpoint_pair(
    ckpt_files: Sequence[str],
    pth_files: Sequence[str],
    *,
    ckpt_filter: Optional[str] = None,
    pth_filter: Optional[str] = None,
    mtime_lookup: Optional[Dict[str, float]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Select the best matching `(ckpt, pth)` pair across flat or nested (`s1/` + `s2/`) layouts."""
    cand_ckpts = [p for p in ckpt_files if _matches_filter(p, ckpt_filter)]
    cand_pths = [p for p in pth_files if _matches_filter(p, pth_filter)]
    if not cand_ckpts or not cand_pths:
        return (cand_ckpts[0] if cand_ckpts else None), (cand_pths[0] if cand_pths else None)

    def _rank_key(p: str) -> Tuple[int, int, float, str]:
        ep, st = extract_epoch_and_step(p)
        mt = mtime_lookup.get(p, 0.0) if mtime_lookup else 0.0
        return (ep, st, mt, p)

    # Prefer pairs sharing the same logical group (e.g. `all-characters/s1` <-> `all-characters/s2`)
    ckpt_groups: Dict[str, List[str]] = {}
    pth_groups: Dict[str, List[str]] = {}
    for c in cand_ckpts:
        ckpt_groups.setdefault(_logical_group(c), []).append(c)
    for p in cand_pths:
        pth_groups.setdefault(_logical_group(p), []).append(p)

    common_groups = sorted(set(ckpt_groups.keys()) & set(pth_groups.keys()))
    if common_groups:
        # Pick the group with highest-ranked ckpt+pth pair (or shallowest group on tie)
        best_pair: Optional[Tuple[str, str]] = None
        best_score: Optional[Tuple[int, int, int, int, int, float]] = None
        for grp in common_groups:
            best_c = max(ckpt_groups[grp], key=_rank_key)
            best_p = max(pth_groups[grp], key=_rank_key)
            ce, cs = extract_epoch_and_step(best_c)
            pe, ps = extract_epoch_and_step(best_p)
            depth_bonus = -grp.count("/")
            mt = (mtime_lookup.get(best_c, 0.0) + mtime_lookup.get(best_p, 0.0)) if mtime_lookup else 0.0
            score = (ce, cs, pe, ps, depth_bonus, mt)
            if best_score is None or score > best_score:
                best_score = score
                best_pair = (best_c, best_p)
        assert best_pair is not None
        return best_pair

    return max(cand_ckpts, key=_rank_key), max(cand_pths, key=_rank_key)


def build_candidate_pairs(ckpt_files: Sequence[str], pth_files: Sequence[str]) -> List[Dict[str, Any]]:
    """Build all logical `(ckpt, pth)` pairings for previewing multi-epoch repos."""
    pairs: List[Dict[str, Any]] = []
    pth_by_group: Dict[str, List[str]] = {}
    for p in pth_files:
        pth_by_group.setdefault(_logical_group(p), []).append(p)

    for c in ckpt_files:
        grp = _logical_group(c)
        matched_pths = pth_by_group.get(grp) or list(pth_files)
        for p in matched_pths:
            ce, cs = extract_epoch_and_step(c)
            pe, ps = extract_epoch_and_step(p)
            pairs.append(
                {
                    "group": grp or ".",
                    "ckpt_file": c,
                    "pth_file": p,
                    "ckpt_epoch": ce,
                    "ckpt_step": cs,
                    "pth_epoch": pe,
                    "pth_step": ps,
                }
            )
    return pairs


def find_checkpoints_in_dir(
    directory: str,
    *,
    recursive: bool = True,
    ckpt_filter: Optional[str] = None,
    pth_filter: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Discover the best `(ckpt_path, pth_path)` pair inside a directory (supports nested `s1/` & `s2/`)."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")

    found_files: List[str] = []
    mtimes: Dict[str, float] = {}
    if recursive:
        for root, _dirs, files in os.walk(directory):
            for fname in files:
                full = os.path.join(root, fname)
                found_files.append(full)
                try:
                    mtimes[full] = os.path.getmtime(full)
                except OSError:
                    mtimes[full] = 0.0
    else:
        for fname in os.listdir(directory):
            full = os.path.join(directory, fname)
            if os.path.isfile(full):
                found_files.append(full)
                try:
                    mtimes[full] = os.path.getmtime(full)
                except OSError:
                    mtimes[full] = 0.0

    rel_map = {os.path.relpath(f, directory).replace("\\", "/"): f for f in found_files}
    ckpts_rel, pths_rel = _classify_checkpoint_files(list(rel_map.keys()))
    rel_mtimes = {rel: mtimes[full] for rel, full in rel_map.items()}
    sel_ckpt, sel_pth = select_checkpoint_pair(
        ckpts_rel,
        pths_rel,
        ckpt_filter=ckpt_filter,
        pth_filter=pth_filter,
        mtime_lookup=rel_mtimes,
    )
    return (rel_map[sel_ckpt] if sel_ckpt else None), (rel_map[sel_pth] if sel_pth else None)


# ---------------------------------------------------------------------------
# HuggingFace URL parsing, inspection, checksum verification & download
# ---------------------------------------------------------------------------

def parse_hf_source(source: str) -> HFSource:
    """Parse a HuggingFace repo ID, `hf://` URI, or full URL (including `/tree/...` and `/blob/...`)."""
    raw = source.strip()
    if not raw:
        raise ValueError("HuggingFace repository URL or repo_id cannot be empty.")

    if raw.startswith("hf://"):
        raw = raw[len("hf://"):].strip("/")
        parts = raw.split("/")
        if len(parts) < 2:
            raise ValueError(f"Invalid hf:// URI: '{source}'")
        repo_id = f"{parts[0]}/{parts[1]}"
        subpath = "/".join(parts[2:]) if len(parts) > 2 else None
        return HFSource(repo_id=repo_id, subpath=subpath)

    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        path_parts = [p for p in parsed.path.split("/") if p]
        # Skip optional `/models/` prefix if present
        if path_parts and path_parts[0] == "models":
            path_parts = path_parts[1:]
        if len(path_parts) < 2:
            raise ValueError(f"Could not extract 'owner/repo' from HuggingFace URL: '{source}'")
        repo_id = f"{path_parts[0]}/{path_parts[1]}"
        revision: Optional[str] = None
        subpath: Optional[str] = None
        if len(path_parts) >= 4 and path_parts[2] in {"tree", "blob", "resolve"}:
            revision = path_parts[3]
            if len(path_parts) > 4:
                subpath = "/".join(path_parts[4:])
        elif len(path_parts) > 2:
            subpath = "/".join(path_parts[2:])
        return HFSource(repo_id=repo_id, revision=revision, subpath=subpath)

    parts = [p for p in raw.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            f"Invalid HuggingFace repo identifier '{source}'. Expected 'owner/repo' or full URL."
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    subpath = "/".join(parts[2:]) if len(parts) > 2 else None
    return HFSource(repo_id=repo_id, subpath=subpath)


def list_hf_checkpoints(
    repo_id_or_url: str,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """List GPT (`.ckpt`), SoVITS (`.pth`), checksum, and preset files in a HuggingFace model repo."""
    src = parse_hf_source(repo_id_or_url)
    eff_revision = revision or src.revision

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=src.repo_id, revision=eff_revision, repo_type="model")

    scoped_files = all_files
    if src.subpath:
        sub_norm = src.subpath.strip("/")
        scoped_files = [f for f in all_files if f == sub_norm or f.startswith(sub_norm + "/")] or all_files

    ckpt_files, pth_files = _classify_checkpoint_files(scoped_files)
    checksum_files = [
        f for f in all_files if os.path.basename(f).lower() in _CHECKSUM_FILENAMES
    ]
    demo_files = [
        f for f in all_files if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg"))
    ]
    preset_archives = [
        f for f in all_files if f.lower().endswith((".zip", ".tar.gz", ".7z"))
    ]
    rec_ckpt, rec_pth = select_checkpoint_pair(ckpt_files, pth_files)

    return {
        "repo_id": src.repo_id,
        "revision": eff_revision or "main",
        "subpath": src.subpath,
        "ckpt_files": ckpt_files,
        "pth_files": pth_files,
        "recommended_pair": {"ckpt_file": rec_ckpt, "pth_file": rec_pth} if (rec_ckpt and rec_pth) else None,
        "candidate_pairs": build_candidate_pairs(ckpt_files, pth_files),
        "checksum_files": checksum_files,
        "demo_files": demo_files,
        "preset_archives": preset_archives,
    }


def parse_sha256sums(content: str) -> Dict[str, str]:
    """Parse standard `SHA256SUMS` lines (`<64-hex>  <path>` or `<64-hex> *<path>`)."""
    mapping: Dict[str, str] = {}
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+[*]?(.+)$", stripped)
        if m:
            digest = m.group(1).lower()
            rel = m.group(2).strip().lstrip("./").replace("\\", "/")
            mapping[rel] = digest
    return mapping


def compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def download_hf_checkpoint_pair(
    repo_id_or_url: str,
    *,
    ckpt_filter: Optional[str] = None,
    pth_filter: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    """Download ONLY the selected `.ckpt` and `.pth` pair from a HuggingFace repo (plus optional SHA256 verification)."""
    listing = list_hf_checkpoints(repo_id_or_url, revision=revision, token=token)
    src = parse_hf_source(repo_id_or_url)
    eff_revision = revision or src.revision

    # If the URL directly pointed at a specific `.ckpt` or `.pth` blob, use it as default filter
    eff_ckpt_filter = ckpt_filter
    eff_pth_filter = pth_filter
    if src.subpath:
        if src.subpath.lower().endswith(".ckpt") and not eff_ckpt_filter:
            eff_ckpt_filter = src.subpath
        elif src.subpath.lower().endswith(".pth") and not eff_pth_filter:
            eff_pth_filter = src.subpath

    ckpt_file, pth_file = select_checkpoint_pair(
        listing["ckpt_files"],
        listing["pth_files"],
        ckpt_filter=eff_ckpt_filter,
        pth_filter=eff_pth_filter,
    )
    if not ckpt_file:
        raise FileNotFoundError(
            f"No matching GPT (.ckpt) file found in '{src.repo_id}' "
            f"(filter={eff_ckpt_filter!r}). Available: {listing['ckpt_files']}"
        )
    if not pth_file:
        raise FileNotFoundError(
            f"No matching SoVITS (.pth) file found in '{src.repo_id}' "
            f"(filter={eff_pth_filter!r}). Available: {listing['pth_files']}"
        )

    logger.info("Downloading selected checkpoint pair from HuggingFace repo '%s':", src.repo_id)
    logger.info("  - GPT (.ckpt):    %s", ckpt_file)
    logger.info("  - SoVITS (.pth):  %s", pth_file)

    local_ckpt = hf_hub_download(
        repo_id=src.repo_id,
        filename=ckpt_file,
        revision=eff_revision,
        repo_type="model",
        token=token,
        cache_dir=cache_dir,
    )
    local_pth = hf_hub_download(
        repo_id=src.repo_id,
        filename=pth_file,
        revision=eff_revision,
        repo_type="model",
        token=token,
        cache_dir=cache_dir,
    )

    checksum_verified = False
    if verify_checksum and listing["checksum_files"]:
        try:
            local_sums = hf_hub_download(
                repo_id=src.repo_id,
                filename=listing["checksum_files"][0],
                revision=eff_revision,
                repo_type="model",
                token=token,
                cache_dir=cache_dir,
            )
            with open(local_sums, "r", encoding="utf-8", errors="ignore") as fh:
                sums = parse_sha256sums(fh.read())

            checked_any = False
            for remote_name, local_path in ((ckpt_file, local_ckpt), (pth_file, local_pth)):
                expected = sums.get(remote_name) or sums.get(os.path.basename(remote_name))
                if expected:
                    actual = compute_file_sha256(local_path)
                    if actual != expected:
                        raise ValueError(
                            f"SHA256 mismatch for '{remote_name}': expected {expected}, got {actual}."
                        )
                    checked_any = True
            checksum_verified = checked_any
        except ValueError:
            raise
        except Exception as exc:
            logger.warning("Skipping optional SHA256SUMS verification due to error: %s", exc)

    return {
        "repo_id": src.repo_id,
        "revision": eff_revision or "main",
        "remote_ckpt": ckpt_file,
        "remote_pth": pth_file,
        "local_ckpt": local_ckpt,
        "local_pth": local_pth,
        "checksum_verified": checksum_verified,
    }
