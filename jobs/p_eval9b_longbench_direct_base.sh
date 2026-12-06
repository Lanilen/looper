# u/claude/p_eval9b_longbench_direct_base: LongBench-v2 short-32 Direct-mode BF16 baselines (64K chars ~16K tok, B=1).
# Avoids the 2048-cap Think truncation (32/32 cut on both stock & v2) and cleanly benchmarks long-context MCQ comprehension:
#   1. stock_T1 (vanilla Qwen3.5-9B BF16)
#   2. stage1_shared_gdn_v2 Quality (halt098+o015)
#   3. stage1_shared_gdn_v2 SkipGate (skip99+halt098+o015)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 LongBench-v2 short-32 Direct baselines: stock_T1 + v2 Quality + v2 SkipGate (64K chars)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn_v2/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_direct_lbv2_s32
mkdir -p "$R"

echo "$(date '+%F %T') === longbench_v2/direct-32 | stock_T1 (B=1, 64K chars) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode direct --backend hf --model "$M" \
  --out "$R/lbv2_d32_stock_T1.jsonl" \
  --limit 32 --samples 1 --par 1 --max-tokens 512 --temp 0 --jobs 8 \
  --T 1

echo "$(date '+%F %T') === longbench_v2/direct-32 | sgdn_v2_h98_o015 (B=1, 64K chars) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode direct --backend hf --model "$M" \
  --out "$R/lbv2_d32_sgdn_v2_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 1 --max-tokens 512 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === longbench_v2/direct-32 | sgdn_v2_skip99_h98_o015 (B=1, 64K chars) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode direct --backend hf --model "$M" \
  --out "$R/lbv2_d32_sgdn_v2_skip99_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 1 --max-tokens 512 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.99 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "=== LONGBENCH-V2 DIRECT-32 BASELINE SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$R/lbv2_d32_stock_T1.graded.jsonl" \
  "$R/lbv2_d32_sgdn_v2_h98_o015.graded.jsonl" \
  "$R/lbv2_d32_sgdn_v2_skip99_h98_o015.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_direct_lbv2_s32/lbv2_d32_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
