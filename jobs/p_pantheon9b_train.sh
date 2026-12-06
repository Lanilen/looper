# u/claude/p_pantheon9b_train: Train full 9B Pantheon v2 bundle (Olympus + 12-Expert Dodekatheon + Delphi
# + class-balanced learned rewind depth + safetensors round-trip + GGUF v3 sidecar export).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "Train 9B Pantheon v2 bundle (Olympus + 12-Expert Dodekatheon + Delphi + GGUF export)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "pantheon" "$HOME/src/pantheon"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export PYTHONPATH="$HOME/src/pantheon:$HOME/src/looper:${PYTHONPATH:-}"
FEAT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/features
BUNDLE=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle
mkdir -p "$BUNDLE"

bash ~/src/looper/bin/looper-env -m looper.pantheon9b train \
  --features-dir "$FEAT" --bundle-out "$BUNDLE" \
  --val-frac 0.25 --epochs-olympus 18 --epochs-spec 12 --epochs-done 18 \
  --depth-loss-weight 0.25 --export-gguf --device cuda

cp "$BUNDLE/pantheon_summary.json" "$BUNDLE/harvest_summary.json" "$d/" 2>/dev/null || true
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -a -E 'PANTHEON9B_TRAIN_DONE|EXPORT_GGUF' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
