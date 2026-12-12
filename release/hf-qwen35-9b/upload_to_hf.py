#!/usr/bin/env python3
"""Safe Hugging Face Hub staging & upload helper for qwen-3.5-9B-Bicameral sidecars.

SAFETY DEFAULT: Always runs in `--dry-run` mode unless `--execute --repo-id <owner/repo>`
is explicitly passed after owner approval. Never duplicates model files on disk (uses
`CommitOperationAdd` directly from canonical paths), blocks upload if `[PENDING` or
`PRE-RELEASE DRAFT` markers or forbidden hostnames exist, and never prints tokens/secrets.

Usage:
  # Verify all files, validate YAML frontmatter, regenerate MANIFEST.json & SHA256SUMS.txt:
  python upload_to_hf.py --dry-run

  # Upload to Hugging Face (ONLY after explicit owner approval & final MMLU-Pro/LCB update):
  python upload_to_hf.py --execute --repo-id Lanilen/qwen-3.5-9B-Bicameral [--private]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

RELEASE_DIR = Path(__file__).resolve().parent


def find_looper_root(override: str | None = None) -> Path:
    cands: list[Path] = []
    if override:
        cands.append(Path(override).expanduser().resolve())
    cands.extend([
        RELEASE_DIR.parents[1],
        Path("/srv/work/src/looper"),
        Path.home() / "src" / "looper",
    ])
    for cand in cands:
        if (cand / "docs" / "assets").is_dir():
            return cand
    return cands[0]


REPO_ROOT = find_looper_root()

# Canonical source paths on perseus (Looper Dr.GRPO v2 + Pantheon v2.2 w/ 768 GDNHeadGates)
LOOP_GGUF = Path("/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf")
LOOP_PT = Path("/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors")
LOOP_JSON = Path("/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.json")
PANTHEON_GGUF = Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/bundle/qwen35-9b-pantheon-v2_2-gates-p45.gguf")
PANTHEON_BUNDLE = Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/bundle")

ASSET_NAMES = (
    "architecture_flow.png",
    "gamma_settling_law.png",
    "final400_budget_curves.png",
    "length_bucket_and_throughput.png",
    "bf16_official_9suites.png",
)

FORBIDDEN_PATTERNS = (
    re.compile(r"\b(?:perseus|kallista|xandros|athenadone|evals-quarantine)\b", re.I),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_logo() -> Path:
    for cand in (
        RELEASE_DIR / "assets" / "qwen_bicameral.png",
        Path("/srv/work/src/bicameral/qwen_bicameral.png"),
        REPO_ROOT / "release" / "hf-qwen35-9b" / "assets" / "qwen_bicameral.png",
    ):
        if cand.is_file():
            return cand
    return RELEASE_DIR / "assets" / "qwen_bicameral.png"


def collect_file_map(pantheon_gguf: Path, pantheon_bundle: Path) -> list[tuple[str, Path]]:
    """Return ordered list of (repo_rel_path, local_abs_path) for HF upload."""
    files: list[tuple[str, Path]] = [
        ("README.md", RELEASE_DIR / "README.md"),
        ("LICENSE", RELEASE_DIR / "LICENSE"),
        (f"gguf/{LOOP_GGUF.name}", LOOP_GGUF),
        (f"gguf/{pantheon_gguf.name}", pantheon_gguf),
        ("pytorch/loop/adapter-200.safetensors", LOOP_PT),
        ("pytorch/loop/adapter-200.json", LOOP_JSON),
    ]
    # Include PyTorch Pantheon v2.2 bundle files (safetensors + json only, no duplicate .gguf)
    if pantheon_bundle.is_dir():
        for p in sorted(pantheon_bundle.rglob("*")):
            if p.is_file() and p.suffix in (".safetensors", ".json"):
                rel = p.relative_to(pantheon_bundle).as_posix()
                files.append((f"pytorch/pantheon_v2_2/{rel}", p))

    # Add model logo + documentation figures under assets/ (matches 0.8B repo layout)
    files.append(("assets/qwen_bicameral.png", find_logo()))
    for name in ASSET_NAMES:
        files.append((f"assets/{name}", REPO_ROOT / "docs" / "assets" / name))

    return files


def validate_model_card(readme_path: Path) -> dict:
    text = readme_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError("README.md missing YAML frontmatter header")
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        raise ValueError("README.md malformed YAML frontmatter")
    meta = yaml.safe_load(parts[1])
    assert meta.get("base_model"), "YAML frontmatter missing base_model"
    assert meta.get("base_model_relation") == "adapter", "Expected base_model_relation: adapter"
    assert meta.get("license") == "mit", "Expected license: mit"

    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(f"Forbidden internal string found in README.md: {m.group(0)!r}")

    low = text.lower()
    has_pending = "[pending" in low or "pre-release draft" in low
    return {"meta": meta, "has_pending_markers": has_pending}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage & upload qwen-3.5-9B-Bicameral sidecar release to HF Hub.")
    ap.add_argument("--dry-run", action="store_true", help="Verify files, YAML, and checksums without uploading.")
    ap.add_argument("--execute", action="store_true", help="Actually create/upload commit to Hugging Face Hub.")
    ap.add_argument("--repo-id", type=str, default="", help="Target HF repo ID, e.g. Lanilen/qwen-3.5-9B-Bicameral")
    ap.add_argument("--private", action="store_true", help="Create repo as private if it does not exist yet.")
    ap.add_argument("--allow-pending", action="store_true", help="Allow upload even if [PENDING] draft markers exist.")
    ap.add_argument("--commit-message", default="Upload qwen-3.5-9B-Bicameral (Recurrent Loop + Pantheon v2.2 & Delphi sidecars)")
    ap.add_argument("--pantheon-gguf", type=Path, default=PANTHEON_GGUF)
    ap.add_argument("--pantheon-bundle", type=Path, default=PANTHEON_BUNDLE)
    args = ap.parse_args()

    if args.execute and args.dry_run:
        ap.error("Pass either --dry-run or --execute, not both.")
    if not args.execute:
        args.dry_run = True

    card_info = validate_model_card(RELEASE_DIR / "README.md")
    files = collect_file_map(args.pantheon_gguf, args.pantheon_bundle)

    missing = [(rel, p) for rel, p in files if not p.exists()]
    if missing:
        for rel, p in missing:
            print(f"ERROR missing source for {rel}: {p}", file=sys.stderr)
        sys.exit(1)

    manifest_entries = []
    sum_lines = []
    total_bytes = 0
    for rel, p in files:
        sz = p.stat().st_size
        total_bytes += sz
        digest = sha256_file(p)
        manifest_entries.append({"path": rel, "bytes": sz, "sha256": digest})
        sum_lines.append(f"{digest}  {rel}")

    manifest = {
        "model_name": "qwen-3.5-9B-Bicameral",
        "base_model": "Qwen/Qwen3.5-9B",
        "base_model_relation": "adapter",
        "license": "mit",
        "total_files": len(files) + 2,
        "total_payload_bytes": total_bytes,
        "has_pending_markers": card_info["has_pending_markers"],
        "recommended_cli_flags": (
            "--loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 "
            "--loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 "
            "--pantheon-effort medium --temp 0 "
            "--rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 "
            "--rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think "
            "--code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0"
        ),
        "files": manifest_entries,
    }
    manifest_path = RELEASE_DIR / "MANIFEST.json"
    sums_path = RELEASE_DIR / "SHA256SUMS.txt"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    upload_list = files + [("MANIFEST.json", manifest_path), ("SHA256SUMS.txt", sums_path)]

    print(f"=== HF Sidecar Release Verification ({'DRY RUN' if args.dry_run else 'EXECUTE'}) ===")
    print(f"  YAML frontmatter : OK (base_model={card_info['meta']['base_model']}, relation={card_info['meta']['base_model_relation']})")
    print(f"  Draft markers    : {'YES ([PENDING] present — update after MMLU-Pro & LCB v6)' if card_info['has_pending_markers'] else 'NONE (ready for public release!)'}")
    print(f"  Files staged     : {len(upload_list)} files, {total_bytes / (1024 * 1024):.2f} MiB payload (zero base weights!)")
    for rel, p in upload_list:
        print(f"    {rel:56s}  {p.stat().st_size / 1024:8.1f} KiB")

    if args.dry_run:
        print("\nDRY RUN COMPLETE — zero network calls made. Re-run with --execute --repo-id <owner/repo> when ready.")
        return

    if not args.repo_id:
        ap.error("--execute requires --repo-id <owner/repo>")
    if card_info["has_pending_markers"] and not args.allow_pending:
        print("ABORTED: README.md still contains [PENDING] draft markers. Update final scores or pass --allow-pending.", file=sys.stderr)
        sys.exit(2)

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for rel, p in upload_list]
    info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=ops,
        commit_message=args.commit_message,
    )
    print(f"\nUPLOAD COMPLETE: {info.commit_url}")


if __name__ == "__main__":
    main()
