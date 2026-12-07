# u/claude/p_eval9b_pantheon_math_code: 9B Full-Kit (Dr.GRPO v2 + SkipGate 85/995 + Pantheon v2 Olympus+Dodekatheon+Delphi)
# on GSM8K-32 (2048), HumanEvalFix-32 (3072, verifying artemis/hephaestus Delphi-only 0 rewinds), and MATH-32 (4096) at effort=medium.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit Pantheon v2 eval (effort=medium): GSM8K-32 + HumanEvalFix-32 + MATH-32" "/mnt/md0/models/qwen3.5-9b"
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

echo "$(date '+%F %T') === 9B Full-Kit effort=medium | GSM8K-32 ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b eval \
  --model "$M" --adapter "$A" --bundle "$B" \
  --set gsm8k --mode think --limit 32 --max-tokens 2048 \
  --effort medium --temp 0 --T 4 --halt-thr 0.98 --omega 0.15 \
  --skip-thr 0.85 --skip-thr-think 0.995 --no-depth-head \
  --out "$R/gsm32_pantheon_med.jsonl" --device cuda

echo "$(date '+%F %T') === 9B Full-Kit effort=medium | HumanEvalFix-32 ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b eval \
  --model "$M" --adapter "$A" --bundle "$B" \
  --set humanevalfix --mode think --limit 32 --max-tokens 3072 \
  --effort medium --temp 0 --T 4 --halt-thr 0.98 --omega 0.15 \
  --skip-thr 0.85 --skip-thr-think 0.995 --no-depth-head \
  --out "$R/hefix32_pantheon_med.jsonl" --device cuda

echo "$(date '+%F %T') === 9B Full-Kit effort=medium | MATH-32 ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b eval \
  --model "$M" --adapter "$A" --bundle "$B" \
  --set math500 --mode think --limit 32 --max-tokens 4096 \
  --effort medium --temp 0 --T 4 --halt-thr 0.98 --omega 0.15 \
  --skip-thr 0.85 --skip-thr-think 0.995 --no-depth-head \
  --out "$R/math32_pantheon_med.jsonl" --device cuda
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_pantheon_v2/{gsm32,hefix32,math32}_pantheon_med.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'PANTHEON9B_EVAL_SUMMARY' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
