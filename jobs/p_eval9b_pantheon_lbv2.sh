# u/claude/p_eval9b_pantheon_lbv2: 9B Full-Kit (Dr.GRPO v2 + SkipGate 85/995 + Pantheon v2 effort=medium)
# on LongBench-v2 short-32 (64K chars ~16K tok, B=1):
#   1. Think mode (2048 cap) — tests whether Delphi breaks the 32/32 cap wall hit by stock (0/32) & Stage-1 v2 (1/32)!
#   2. Direct mode (512 cap) — apples-to-apples vs stock_T1 (12.5%) & v2_skip99 (15.6%) baselines.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit Pantheon v2 eval on LongBench-v2 short-32 (Think 2K + Direct 512, 64K chars)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "pantheon" "$HOME/src/pantheon"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export PYTHONPATH="$HOME/src/pantheon:$HOME/src/looper:${PYTHONPATH:-}"
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors
B=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle
R=/mnt/md0/evals/runs/q35_9b_pantheon_v2
mkdir -p "$R"

echo "$(date '+%F %T') === 9B Full-Kit effort=medium | LongBench-v2 short-32 Think (2048 cap, 64K chars) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b eval \
  --model "$M" --adapter "$A" --bundle "$B" \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode think --limit 32 --max-tokens 2048 \
  --effort medium --temp 0 --T 4 --halt-thr 0.98 --omega 0.15 \
  --skip-thr 0.85 --skip-thr-think 0.995 --no-depth-head \
  --out "$R/lbv2_s32_think_pantheon_med.jsonl" --device cuda

echo "$(date '+%F %T') === 9B Full-Kit effort=off | LongBench-v2 short-32 Direct (512 cap, 64K chars) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b eval \
  --model "$M" --adapter "$A" --bundle "$B" \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode direct --limit 32 --max-tokens 512 \
  --effort off --temp 0 --T 4 --halt-thr 0.98 --omega 0.15 \
  --skip-thr 0.995 --skip-thr-think 0.995 --no-depth-head \
  --out "$R/lbv2_s32_direct_pantheon.jsonl" --device cuda
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_pantheon_v2/lbv2_s32_*.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'PANTHEON9B_EVAL_SUMMARY' "$d/results.txt" | tail -4 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
