#!/usr/bin/env python3
"""
download_models_from_hf.py
==========================
Downloads all 29 IndianMatter model checkpoints, surrogates, and universal
potentials from Hugging Face Hub (`SaiSubodh/indianmatter-models`).

Usage:
  python scripts/download_models_from_hf.py
  python scripts/download_models_from_hf.py --repo-id SaiSubodh/indianmatter-models --target-dir property_prediction_models/hf_weights
"""

import argparse
import os
import sys
from pathlib import Path


def download_models(target_dir: str = None, repo_id: str = None, token: str = None) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Error: huggingface_hub is required. Install via: pip install huggingface_hub")
        return 1

    project_root = Path(__file__).resolve().parent.parent
    repo_id = repo_id or os.getenv("HF_MODEL_REPO_ID", "SaiSubodh/indianmatter-models")
    dest = Path(target_dir) if target_dir else (project_root / "property_prediction_models" / "hf_weights")
    dest.mkdir(parents=True, exist_ok=True)

    auth_token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None

    print("=" * 68)
    print(" IndianMatter Hugging Face Model Hub Downloader")
    print(f" Repository : https://huggingface.co/{repo_id}")
    print(f" Destination: {dest}")
    print("=" * 68)

    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        token=auth_token,
    )

    print(f"\nSuccessfully downloaded all model checkpoints to: {path}")
    print("All backend/inference loaders automatically detect weights inside this directory.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download IndianMatter checkpoints from Hugging Face Hub")
    parser.add_argument("positional_target", nargs="?", default=None, help="Optional target directory")
    parser.add_argument("--target-dir", dest="target_dir", default=None, help="Target download directory")
    parser.add_argument("--repo-id", dest="repo_id", default=None, help="Hugging Face model repository ID")
    parser.add_argument("--token", dest="token", default=None, help="Optional Hugging Face access token")
    args = parser.parse_args()

    resolved_target = args.target_dir or args.positional_target
    return download_models(target_dir=resolved_target, repo_id=args.repo_id, token=args.token)


if __name__ == "__main__":
    sys.exit(main())
