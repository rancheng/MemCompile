#!/usr/bin/env python3
"""Stage and publish MemCompile Space + Results Dataset to Hugging Face Hub.

Usage:
    # Verify bundle locally without uploading:
    python scripts/deploy_hf.py --namespace rancheng --release v0.1.0 --dry-run

    # Publish dataset first, then Gradio Space (requires HF_TOKEN):
    HF_TOKEN=hf_... python scripts/deploy_hf.py --namespace rancheng --release v0.1.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_bundles(build_dir: Path, *, include_src_in_space: bool = True) -> Dict[str, List[str]]:
    """Build self-contained upload directories inside owned subdirectories of `build_dir` (never wipes unrelated files!)."""
    build_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = build_dir / "memcompile_hf_dataset"
    space_dir = build_dir / "memcompile_hf_space"
    manifest_path = build_dir / "memcompile_hf_manifest.json"
    for owned in (dataset_dir, space_dir):
        if owned.exists():
            shutil.rmtree(owned)
    dataset_dir.mkdir(parents=True)
    space_dir.mkdir(parents=True)

    # 1. Stage Dataset bundle (Dataset Card + frozen LongMemEval-V2 manifests & splits)
    shutil.copy2(REPO_ROOT / "huggingface/dataset/README.md", dataset_dir / "README.md")
    bench_src = REPO_ROOT / "benchmarks/longmemeval_v2"
    dataset_files: List[str] = ["README.md"]
    for rel in [
        "FINAL_422_ANALYSIS.json",
        "FINAL_LOCKED_302_ANALYSIS.json",
        "verifier_2x2_replay.json",
        "PREREGISTRATION_V6.json",
        "FROZEN_CODE_V21.sha256",
        "FROZEN_CODE_V5.sha256",
        "FROZEN_CODE_V6.sha256",
    ]:
        src = bench_src / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required benchmark artifact: {src}")
        shutil.copy2(src, dataset_dir / rel)
        dataset_files.append(rel)

    splits_src = bench_src / "splits"
    if splits_src.exists():
        shutil.copytree(splits_src, dataset_dir / "splits")
        for p in sorted((dataset_dir / "splits").rglob("*")):
            if p.is_file():
                dataset_files.append(str(p.relative_to(dataset_dir)))

    # 2. Stage Space bundle (app.py + README.md + requirements.txt + vendored memcompile package for immediate CPU boot)
    for fname in ("app.py", "README.md"):
        shutil.copy2(REPO_ROOT / "huggingface/space" / fname, space_dir / fname)
    space_files = ["app.py", "README.md", "requirements.txt"]
    if include_src_in_space:
        # Vendor pure-Python src/memcompile so the Space boots immediately even before PyPI publish!
        shutil.copytree(
            REPO_ROOT / "src/memcompile",
            space_dir / "memcompile",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (space_dir / "requirements.txt").write_text("gradio>=5.0.0,<6.0.0\n", encoding="utf-8")
        for p in sorted((space_dir / "memcompile").rglob("*.py")):
            space_files.append(str(p.relative_to(space_dir)))
    else:
        shutil.copy2(REPO_ROOT / "huggingface/space/requirements.txt", space_dir / "requirements.txt")

    # Write deterministic SHA-256 manifest for both bundles
    manifest = {
        "dataset": {rel: sha256_file(dataset_dir / rel) for rel in sorted(dataset_files)},
        "space": {rel: sha256_file(space_dir / rel) for rel in sorted(space_files)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"dataset": sorted(dataset_files), "space": sorted(space_files)}


def publish_hf(build_dir: Path, namespace: str, release: str) -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to publish (omit for --dry-run).")
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub: pip install 'memcompile[hf]'") from exc

    api = HfApi(token=token)
    dataset_repo = f"{namespace}/memcompile-results"
    space_repo = f"{namespace}/memcompile-demo"

    # Publish Dataset first so Space can reference it
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=dataset_repo,
        repo_type="dataset",
        folder_path=str(build_dir / "memcompile_hf_dataset"),
        commit_message=f"Publish MemCompile results {release}",
    )
    print(f"[HF] Published Dataset -> https://huggingface.co/datasets/{dataset_repo}")

    api.create_repo(repo_id=space_repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(
        repo_id=space_repo,
        repo_type="space",
        folder_path=str(build_dir / "memcompile_hf_space"),
        commit_message=f"Publish MemCompile Space {release}",
    )
    print(f"[HF] Published Space   -> https://huggingface.co/spaces/{space_repo}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage and publish MemCompile to Hugging Face Hub.")
    parser.add_argument("--namespace", required=True, help="HF username or organization (e.g. rancheng)")
    parser.add_argument("--release", default="v0.1.0", help="Release tag for commit message")
    parser.add_argument("--build-dir", default=str(REPO_ROOT / "dist" / "hf_staging"))
    parser.add_argument("--dry-run", action="store_true", help="Stage and checksum locally without network upload")
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    staged = stage_bundles(build_dir, include_src_in_space=True)
    print(
        json.dumps(
            {
                "mode": "dry-run" if args.dry_run else "publish",
                "namespace": args.namespace,
                "release": args.release,
                "dataset_repo": f"{args.namespace}/memcompile-results",
                "space_repo": f"{args.namespace}/memcompile-demo",
                "dataset_files": len(staged["dataset"]),
                "space_files": len(staged["space"]),
                "manifest": str(build_dir / "memcompile_hf_manifest.json"),
            },
            indent=2,
        )
    )
    if not args.dry_run:
        publish_hf(build_dir, args.namespace, args.release)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
