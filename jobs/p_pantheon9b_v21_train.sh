# u/claude/p_pantheon9b_v21_train: Merge apollo shards, train 9B Pantheon v2.1 (with 12-domain router refit), export qwen35-9b-pantheon-v2_1.gguf, and verify test-pantheon
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Pantheon v2.1 train + 12-domain router refit + GGUF export" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "pantheon" "$HOME/src/pantheon"
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export PYTHONPATH="$HOME/src/pantheon:$HOME/src/looper:${PYTHONPATH:-}"
ROOT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1
FEAT="$ROOT/features"
OLD_FEAT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/features
BUNDLE="$ROOT/bundle"
mkdir -p "$FEAT" "$BUNDLE"

echo "$(date '+%F %T') === Merge apollo shards + link unchanged 9 domains ==="
bash ~/src/looper/bin/looper-env - << 'PYEOF'
import os, torch
from pathlib import Path

old_f = Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/features")
new_f = Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/features")

# Merge apollo: old 24 + s0 + s1 (dedup by id)
merged = []
seen = set()
for p in [old_f / "features_apollo_math.pt", new_f / "features_apollo_math_s0.pt", new_f / "features_apollo_math_s1.pt"]:
    if not p.exists():
        print(f"WARN missing {p}")
        continue
    trs = torch.load(str(p), map_location="cpu", weights_only=False)
    for t in trs:
        tid = str(t.get("id", ""))
        if tid and tid in seen:
            continue
        seen.add(tid)
        merged.append(t)
out_ap = new_f / "features_apollo_math.pt"
torch.save(merged, str(out_ap.with_suffix(".pt.tmp")))
os.replace(out_ap.with_suffix(".pt.tmp"), out_ap)
print(f"Merged apollo: {len(merged)} unique traces -> {out_ap}")

# Link unchanged 9 domains
for f in sorted(old_f.glob("features_*.pt")):
    if any(k in f.name for k in ("artemis", "hephaestus", "apollo")):
        continue
    dst = new_f / f.name
    if not dst.exists():
        os.symlink(str(f), str(dst))
        print(f"Linked {f.name}")
PYEOF

echo "$(date '+%F %T') === Train 9B Pantheon v2.1 + 12-domain Router Refit + GGUF Export ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b train \
  --features-dir "$FEAT" \
  --bundle-out "$BUNDLE" \
  --router-anchors "$ROOT/router_anchors.pt" \
  --gguf-name qwen35-9b-pantheon-v2_1.gguf \
  --val-frac 0.25 \
  --epochs-olympus 18 --epochs-spec 12 --epochs-done 18 \
  --depth-loss-weight 0.25 --export-gguf --device cuda

echo "$(date '+%F %T') === Verify test-pantheon on exported qwen35-9b-pantheon-v2_1.gguf ==="
BIN="$HOME/src/llama-loop-9b-v2/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
"$BIN/test-pantheon" "$BUNDLE/qwen35-9b-pantheon-v2_1.gguf"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 2h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp -f /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/pantheon_summary.json /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/harvest_summary.json "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'ROUTER REFIT|ROUTER PER-DOMAIN|EXPORT_GGUF|PANTHEON9B_TRAIN_DONE|ALL PASSED' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
