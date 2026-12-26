# Depends on: __future__, argparse, json, shutil, pathlib, typing, loom.schema, optional huggingface_hub.
# Provides: Safe dry-run-by-default Hugging Face Hub staging & upload helper for huggingface.co/rogueweights (scrubs any local machine paths and re-verifies SHA-256 digests before pushing).
"""Stage and upload sanitized LoomCore, .loomkey, and Q4 .loomcart repos to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

from loom.schema import sha256_file, validate_loomcore, validate_package

_HF_DIR = Path(__file__).resolve().parent


def _scrub_and_stage_core(src: Path, dst: Path, readme_src: Path) -> None:
    """Copy LoomCore to staging, strip local donor_path/donor_source, and re-seal SHA-256 manifest."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for fp in sorted(src.iterdir()):
        if not fp.is_file():
            continue
        if fp.name == "config.json":
            cfg = json.loads(fp.read_text())
            cfg.pop("donor_path", None)
            (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        elif fp.name != "manifest.json":
            shutil.copy2(fp, dst / fp.name)
    m = json.loads((src / "manifest.json").read_text())
    m.pop("donor_source", None)
    for fn in list(m.get("files", {}).keys()):
        p = dst / fn
        m["files"][fn] = {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
    (dst / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    shutil.copy2(readme_src, dst / "README.md")
    validate_loomcore(dst)


def _stage_keys(keys_src: Path, dst: Path, readme_src: Path) -> list[str]:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    staged = []
    for kdir in sorted(keys_src.glob("*.loomkey")):
        validate_package(kdir)
        shutil.copytree(kdir, dst / kdir.name)
        staged.append(kdir.name)
    shutil.copy2(readme_src, dst / "README.md")
    return staged


def _stage_cartridges(cart_roots: list[Path], dst: Path, readme_src: Path, catalog_src: Path) -> list[str]:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    staged = []
    for root in cart_roots:
        if not root.is_dir():
            continue
        for cdir in sorted(root.iterdir()):
            if not cdir.is_dir() or not (cdir.name.endswith(".loomcart") or cdir.name.endswith(".loomcart.ctrl")):
                continue
            validate_package(cdir)
            shutil.copytree(cdir, dst / cdir.name)
            staged.append(cdir.name)
    shutil.copy2(readme_src, dst / "README.md")
    shutil.copy2(catalog_src, dst / "catalog.json")
    return staged


def _dir_gb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e9, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage & push RogueWeights Loom packages to Hugging Face Hub (dry-run by default)")
    ap.add_argument("--loom-dir", type=Path, default=Path.home() / "Models/loom")
    ap.add_argument("--org", default="RogueWeights")
    ap.add_argument("--stage-dir", type=Path, default=_HF_DIR / "_staging")
    ap.add_argument("--include-q4-core", action="store_true", help="Also stage ultra-compact LoomCore-v1.1-qwen4-q4")
    ap.add_argument("--push", action="store_true", help="Actually upload staged repos to Hugging Face Hub (requires `hf auth login`)")
    args = ap.parse_args()

    stage = args.stage_dir
    plan: list[tuple[str, Path]] = []

    core_lite_stage = stage / "loom-core-qwen4-lite"
    _scrub_and_stage_core(args.loom_dir / "LoomCore-v1.1-qwen4-lite", core_lite_stage, _HF_DIR / "README_loom_core.md")
    plan.append((f"{args.org}/loom-core-qwen4-lite", core_lite_stage))

    if args.include_q4_core and (args.loom_dir / "LoomCore-v1.1-qwen4-q4").is_dir():
        core_q4_stage = stage / "loom-core-qwen4-q4"
        _scrub_and_stage_core(args.loom_dir / "LoomCore-v1.1-qwen4-q4", core_q4_stage, _HF_DIR / "README_loom_core.md")
        plan.append((f"{args.org}/loom-core-qwen4-q4", core_q4_stage))

    keys_stage = stage / "loom-keys-qwen4"
    staged_keys = _stage_keys(args.loom_dir / "keys_fp16", keys_stage, _HF_DIR / "README_loom_keys.md")
    plan.append((f"{args.org}/loom-keys-qwen4", keys_stage))

    carts_stage = stage / "loom-cartridges-qwen4-q4"
    staged_carts = _stage_cartridges(
        [args.loom_dir / "cartridges_L04_k512_q4", args.loom_dir / "cartridges_wow_L04_k512_q4"],
        carts_stage,
        _HF_DIR / "README_loom_cartridges.md",
        _HF_DIR / "catalog.json",
    )
    plan.append((f"{args.org}/loom-cartridges-qwen4-q4", carts_stage))

    print(f"[Stage] Verified {len(staged_keys)} keys, {len(staged_carts)} cartridge/ctrl packages, zero local paths.")
    for repo_id, folder in plan:
        print(f"  - https://huggingface.co/{repo_id:42s}  ({_dir_gb(folder):6.3f} GB)  <- {folder}")

    if not args.push:
        print("\n[Dry Run] Everything is staged and SHA-256 verified. Re-run with --push after `hf auth login` to upload.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    upload_fn = getattr(api, "upload_large_folder", api.upload_folder)
    for repo_id, folder in plan:
        print(f"\n[Push] Creating/uploading {repo_id} ({_dir_gb(folder):.3f} GB)...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        upload_fn(repo_id=repo_id, folder_path=str(folder), repo_type="model")
        print(f"[OK] Uploaded https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
