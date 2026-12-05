# u/claude/p_eval9b_longbench_base: LongBench-v2 (short slice, 32 items, 64K-char cap ~16K tok, B=1 greedy Think)
# Apples-to-apples BF16 baselines on perseus R9700: stock_T1 (vanilla 9B) and stage1_shared_gdn_v2 (pre-Dr.GRPO).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 LongBench-v2 short-32 baselines: stock_T1 + stage1_shared_gdn_v2 (B=1, 64K chars)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn_v2/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_think_lbv2_s32
mkdir -p "$R"

echo "$(date '+%F %T') === longbench_v2/short-32 | stock_T1 (B=1, 64K chars) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode think --backend hf --model "$M" \
  --out "$R/lbv2_s32_stock_T1.jsonl" \
  --limit 32 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --T 1

echo "$(date '+%F %T') === longbench_v2/short-32 | sgdn_v2_h98_o015 (B=1, 64K chars) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode think --backend hf --model "$M" \
  --out "$R/lbv2_s32_sgdn_v2_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "=== LONGBENCH-V2 SHORT-32 BASELINE SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$R/lbv2_s32_stock_T1.graded.jsonl" \
  "$R/lbv2_s32_sgdn_v2_h98_o015.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_lbv2_s32/lbv2_s32_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
