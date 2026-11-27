"""Command-line interface for Genie-TTS model converter (`python -m genie_tts.Converter` / `genie-convert`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional

from .Converter import (
    convert,
    convert_directory,
    convert_from_huggingface,
    convert_vocoder,
    inspect_checkpoint,
    list_hf_checkpoints,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="genie-convert",
        description=(
            "Convert GPT-SoVITS (v2 / v2Pro / v2ProPlus / v4 / v5dev / v5turbo) checkpoints to Genie ONNX without PyTorch.\n"
            "Supports local .ckpt/.pth/.safetensors files (including V4/V5 LoRA merging), nested local directories "
            "(e.g. s1/ + s2/), 48kHz HiFi-GAN vocoder conversion, and direct HuggingFace repository URLs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    src = parser.add_argument_group("Input Source (pick one)")
    src.add_argument("--ckpt", help="Local GPT (.ckpt or .safetensors) file path.")
    src.add_argument("--pth", help="Local SoVITS (.pth or .safetensors) file path.")
    src.add_argument("--dir", dest="source_dir", help="Local directory containing .ckpt and .pth (searched recursively).")
    src.add_argument(
        "--hf",
        dest="hf_repo",
        help="HuggingFace model repo ID or URL (e.g. https://huggingface.co/Moear/AzurLane-GPT-SoVITS-v2ProPlus).",
    )
    src.add_argument("--inspect", dest="inspect_pth", help="Inspect a local .pth (and optional --ckpt) without converting.")
    src.add_argument("--vocoder-only", dest="vocoder_only_pth", help="Convert only a V4/V5 48kHz HiFi-GAN vocoder.pth -> ONNX.")

    sel = parser.add_argument_group("Selection & Options")
    sel.add_argument("-o", "--output", dest="output_dir", help="Target directory for converted Genie ONNX files.")
    sel.add_argument("--list", action="store_true", help="With --hf, list available .ckpt/.pth files and pairs without downloading.")
    sel.add_argument("--ckpt-filter", help="Substring or glob to pick a specific .ckpt (e.g. 'e14' or '*e12*').")
    sel.add_argument("--pth-filter", help="Substring or glob to pick a specific .pth (e.g. 'e8').")
    sel.add_argument("--revision", help="Optional HuggingFace branch/tag/commit revision.")
    sel.add_argument("--token", help="Optional HuggingFace access token (or set HF_TOKEN env var).")
    sel.add_argument(
        "--model-type",
        default="auto",
        choices=("auto", "v2", "v2Pro", "v2ProPlus", "v4", "v5dev", "v5turbo"),
        help="Override auto-detected SoVITS architecture (default: auto).",
    )
    sel.add_argument("--base-model", dest="base_model_path", help="Local pretrained V4/V5 base .pth for LoRA merging.")
    sel.add_argument("--vocoder", dest="vocoder_pth_path", help="Optional V4/V5 vocoder.pth to bundle into the output directory.")
    sel.add_argument("--no-verify", action="store_true", help="Skip post-conversion artifact & offset verification.")
    sel.add_argument("--verify-ort", action="store_true", help="Also verify by loading all generated ONNX sessions in ORT.")
    sel.add_argument("--no-checksum", action="store_true", help="Skip SHA256SUMS verification for HuggingFace downloads.")
    sel.add_argument("--json", dest="as_json", action="store_true", help="Print machine-readable JSON output.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.inspect_pth:
            info = inspect_checkpoint(args.inspect_pth, ckpt_path=args.ckpt)
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return 0 if info.get("supported") else 2

        if args.hf_repo and args.list:
            listing = list_hf_checkpoints(args.hf_repo, revision=args.revision, token=args.token)
            if args.as_json:
                print(json.dumps(listing, indent=2, ensure_ascii=False))
            else:
                print(f"Repository: {listing['repo_id']} (revision: {listing['revision']})")
                print(f"GPT (.ckpt) files ({len(listing['ckpt_files'])}):")
                for f in listing["ckpt_files"]:
                    print(f"  - {f}")
                print(f"SoVITS (.pth) files ({len(listing['pth_files'])}):")
                for f in listing["pth_files"]:
                    print(f"  - {f}")
                if listing["recommended_pair"]:
                    rp = listing["recommended_pair"]
                    print(f"Recommended default pair:\n  ckpt: {rp['ckpt_file']}\n  pth:  {rp['pth_file']}")
            return 0

        if not args.output_dir:
            parser.error("--output / -o is required for conversion.")

        if args.vocoder_only_pth:
            out_onnx = convert_vocoder(args.vocoder_only_pth, args.output_dir)
            payload = {"status": "success", "vocoder_onnx": out_onnx}
            print(json.dumps(payload, indent=2, ensure_ascii=False) if args.as_json else f"Converted vocoder -> {out_onnx}")
            return 0

        verify = not args.no_verify
        if args.hf_repo:
            result = convert_from_huggingface(
                args.hf_repo,
                args.output_dir,
                ckpt_filter=args.ckpt_filter,
                pth_filter=args.pth_filter,
                revision=args.revision,
                token=args.token,
                model_type=args.model_type,
                verify=verify,
                verify_ort=args.verify_ort,
                verify_checksum=not args.no_checksum,
                base_model_path=args.base_model_path,
                vocoder_pth_path=args.vocoder_pth_path,
            )
        elif args.source_dir:
            result = convert_directory(
                args.source_dir,
                args.output_dir,
                ckpt_filter=args.ckpt_filter,
                pth_filter=args.pth_filter,
                model_type=args.model_type,
                verify=verify,
                verify_ort=args.verify_ort,
                base_model_path=args.base_model_path,
                vocoder_pth_path=args.vocoder_pth_path,
            )
        elif args.ckpt and args.pth:
            result = convert(
                args.ckpt,
                args.pth,
                args.output_dir,
                model_type=args.model_type,
                verify=verify,
                verify_ort=args.verify_ort,
                base_model_path=args.base_model_path,
                vocoder_pth_path=args.vocoder_pth_path,
            )
        else:
            parser.error("Provide --ckpt + --pth, --dir, --hf, --vocoder-only, or --inspect.")
            return 2

        if args.as_json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            size_mb = result["total_size_bytes"] / (1024 * 1024)
            print(
                f"Converted successfully ({result['model_type']}, {size_mb:.1f} MB, "
                f"{len(result['files'])} files) -> {result['output_dir']}"
            )
        return 0
    except Exception as exc:
        if args.as_json:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
