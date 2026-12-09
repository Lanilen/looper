#!/usr/bin/env python3
"""Stage and (only with explicit --execute) upload the Qwen3.5-9B Looper + Pantheon v2.1 sidecar kit to Hugging Face.

SAFETY GUARDRAILS:
  - Defaults to DRY-RUN mode (zero network upload unless --execute is explicitly passed).
  - Blocks upload if README.md still contains '[PENDING' placeholders or lab hostnames.
  - Never prints or copies tokens/secrets (uses standard huggingface_hub auth from ~/.cache/huggingface/token or HF_TOKEN).

Usage (dry-run verification):
    python upload_to_hf.py --repo-id Lanilen/qwen-3.5-9B-Bicameral

Usage (actual upload after final v2.1 results are filled in and owner approves):
    python upload_to_hf.py \
        --repo-id Lanilen/qwen-3.5-9B-Bicameral \
        --stage-dir /mnt/md0/looper-runs/qwen35-9b/hf_stage \
        --execute
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

CARD_DIR = Path(__file__).resolve().parent


def find_looper_root(override: str | None = None) -> Path:
    cands: list[Path] = []
    if override:
        cands.append(Path(override).expanduser().resolve())
    cands.extend([
        CARD_DIR.parents[1],
        Path("/srv/work/src/looper"),
        Path.home() / "src" / "looper",
    ])
    for cand in cands:
        if (cand / "docs" / "assets").is_dir():
            return cand
    return cands[0]


REPO_ROOT = find_looper_root()

DEFAULT_SOURCES = {
    "gguf/qwen35-9b-loop-drgrpo-v2.gguf": Path("/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"),
    "gguf/qwen35-9b-pantheon-v2_1.gguf": Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1.gguf"),
    "pytorch/loop/adapter.safetensors": Path("/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors"),
    "pytorch/loop/adapter.json": Path("/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.json"),
}
PANTHEON_BUNDLE_DIR = Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle")
ASSET_NAMES = (
    "architecture_flow.png",
    "gamma_settling_law.png",
    "final400_budget_curves.png",
    "length_bucket_and_throughput.png",
)
FORBIDDEN_PATTERNS = (
    re.compile(r"\b(?:perseus|kallista|xandros)\b", re.I),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev(repo: Path) -> str:
    p = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else "unknown"


def audit_card(readme_path: Path, allow_pending: bool) -> list[str]:
    errs: list[str] = []
    txt = readme_path.read_text(encoding="utf-8")
    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(txt)
        if m:
            errs.append(f"Forbidden pattern matched in README.md: {m.group(0)!r}")
    if (not allow_pending) and "[PENDING" in txt:
        errs.append("README.md still contains '[PENDING' placeholder(s) — fill in final v2.1 numbers before --execute.")
    return errs


def find_logo() -> Path:
    for cand in (
        CARD_DIR / "assets" / "qwen_bicameral.png",
        Path("/srv/work/src/bicameral/qwen_bicameral.png"),
        REPO_ROOT / "release" / "hf-qwen35-9b" / "assets" / "qwen_bicameral.png",
    ):
        if cand.is_file():
            return cand
    return CARD_DIR / "assets" / "qwen_bicameral.png"


def collect_files() -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = [
        ("README.md", CARD_DIR / "README.md"),
        ("LICENSE", CARD_DIR / "LICENSE"),
        ("assets/qwen_bicameral.png", find_logo()),
    ]
    for name in ASSET_NAMES:
        items.append((f"assets/{name}", REPO_ROOT / "docs" / "assets" / name))
    for rel, src in DEFAULT_SOURCES.items():
        items.append((rel, src))
    # Include PyTorch Pantheon v2.1 bundle files (excluding duplicate .gguf)
    if PANTHEON_BUNDLE_DIR.is_dir():
        for p in sorted(PANTHEON_BUNDLE_DIR.rglob("*")):
            if not p.is_file() or p.suffix == ".gguf":
                continue
            rel = p.relative_to(PANTHEON_BUNDLE_DIR).as_posix()
            items.append((f"pytorch/pantheon_v2_1/{rel}", p))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="Target Hugging Face model repo ID (e.g. Lanilen/qwen-3.5-9B-Bicameral)")
    ap.add_argument("--stage-dir", default="/mnt/md0/looper-runs/qwen35-9b/hf_stage", help="Local staging directory")
    ap.add_argument("--private", action="store_true", help="Create repo as private if it does not exist")
    ap.add_argument("--commit-message", default="Upload qwen-3.5-9B-Bicameral sidecar kit")
    ap.add_argument("--allow-pending", action="store_true", help="Allow '[PENDING' placeholders during dry-run checks")
    ap.add_argument("--execute", action="store_true", help="Actually upload to Hugging Face (default is dry-run only)")
    a = ap.parse_args()

    errs = audit_card(CARD_DIR / "README.md", allow_pending=(a.allow_pending or not a.execute))
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    items = collect_files()
    missing = [(rel, str(src)) for rel, src in items if not src.exists()]
    if missing:
        print("ERROR: Missing release source files:", file=sys.stderr)
        for rel, src in missing:
            print(f"  {rel} -> {src}", file=sys.stderr)
        sys.exit(1)

    total_bytes = sum(src.stat().st_size for _, src in items)
    print(f"=== HF Release Manifest for {a.repo_id} ({len(items)} files, {total_bytes / (1024*1024):.1f} MiB) ===")
    for rel, src in items:
        sz = src.stat().st_size
        if sz >= 1024 * 1024:
            sz_s = f"{sz / (1024*1024):6.1f} MiB"
        else:
            sz_s = f"{sz / 1024:6.1f} KiB"
        print(f"  {sz_s}  {rel}")

    if not a.execute:
        has_pending = "[PENDING" in (CARD_DIR / "README.md").read_text(encoding="utf-8")
        print("\n[DRY-RUN] Verified all files exist and passed hostname/secret audit.")
        if has_pending:
            print("[DRY-RUN] Note: README.md still has '[PENDING FINAL v2.1]' placeholders (blocked until filled in).")
        print("[DRY-RUN] Re-run with --execute once final numbers are filled in and owner approves upload.")
        return

    stage = Path(a.stage_dir)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    manifest = {
        "repo_id": a.repo_id,
        "base_model": "Qwen/Qwen3.5-9B",
        "looper_commit": git_rev(REPO_ROOT),
        "locked_flags": {
            "loop_passes": 4,
            "loop_halt_thr": 0.98,
            "loop_omega": 0.15,
            "loop_skip_thr_think": 0.995,
            "loop_skip_thr_answer": 0.85,
            "pantheon_effort": "medium",
            "rw_temp_mode": "step",
            "rw_temp_val": 0.4,
            "rw_temp_step_offset": 1,
            "rw_temp_cooloff_mult": 1.5,
            "rw_temp_cool_after_think": True,
            "code_splice_only": True,
            "code_strict_guard": True,
            "code_max_rewinds": 4,
            "code_rewind_alpha": 1.0,
        },
        "files": {},
    }
    for rel, src in items:
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest["files"][rel] = {
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(items) + 1} files with SHA-256 checksums -> {stage}")

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=a.repo_id, repo_type="model", private=a.private, exist_ok=True)
    url = api.upload_folder(
        repo_id=a.repo_id,
        repo_type="model",
        folder_path=str(stage),
        commit_message=a.commit_message,
    )
    print(f"UPLOAD COMPLETE: {url}")


if __name__ == "__main__":
    main()
