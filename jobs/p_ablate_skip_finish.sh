# u/claude/p_ablate_skip_finish: Finish remaining 24/32 items of Arm 3 (MMLU-Pro-32) + complete 4-domain & true B=1
# verification of the winning Arm 2 (base SkipGateHead calibrated to skip85 / think=0.99, ~20-33% skip in <think>).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "Finish SkipGate ablation (Arm 3 MMLU-32 + Arm 2 MATH-32/HEFix-32/true B=1)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
BASE_A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn_v2/adapter-600.safetensors
RS_A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn_v2_skip_rs/adapter-200.safetensors
RG=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
RM=/mnt/md0/evals/runs/q35_9b_hf_think_math32
RML=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
RH=/mnt/md0/evals/runs/q35_9b_hf_think_hefix32
mkdir -p "$RG" "$RM" "$RML" "$RH"

echo "$(date '+%F %T') === Resume Arm 3 (rs_guard): MMLU-Pro-32 (remaining 24/32) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$RML/mmlu32_sgdn_v2_ablate_arm3_rs.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$RS_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === Arm 2 (skip85/t99): MATH-32 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set math500 --mode think --backend hf --model "$M" \
  --out "$RM/math32_sgdn_v2_ablate_arm2_thr.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$BASE_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === Arm 2 (skip85/t99): HumanEvalFix-32 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$RH/hefix32_sgdn_v2_ablate_arm2_thr.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 --temp 0 --jobs 8 \
  --adapter "$BASE_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === TRUE B=1 CHECK (Arm 2 skip85/t99): gsm8k/think-12 ==="
t0=$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm12_sgdn_v2_b1_arm2_t99.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$BASE_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL v2_arm2_t99=$(( $(date +%s) - t0 ))s"

echo "=== COMPLETE 4-ARM + 4-DOMAIN SKIPGATE SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$RG/gsm48_sgdn_v2_h98_o015.graded.jsonl" \
  "$RG/gsm48_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RG/gsm48_sgdn_v2_ablate_arm2_thr.graded.jsonl" \
  "$RG/gsm48_sgdn_v2_ablate_arm3_rs.graded.jsonl" \
  "$RML/mmlu32_sgdn_v2_h98_o015.graded.jsonl" \
  "$RML/mmlu32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RML/mmlu32_sgdn_v2_ablate_arm2_thr.graded.jsonl" \
  "$RML/mmlu32_sgdn_v2_ablate_arm3_rs.graded.jsonl" \
  "$RM/math32_sgdn_v2_h98_o015.graded.jsonl" \
  "$RM/math32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RM/math32_sgdn_v2_ablate_arm2_thr.graded.jsonl" \
  "$RH/hefix32_sgdn_v2_h98_o015.graded.jsonl" \
  "$RH/hefix32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RH/hefix32_sgdn_v2_ablate_arm2_thr.graded.jsonl" \
  "$RG/gsm12_sgdn_v2_b1_skip_off.graded.jsonl" \
  "$RG/gsm12_sgdn_v2_b1_skip85_t95.graded.jsonl" \
  "$RG/gsm12_sgdn_v2_b1_arm2_t99.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_*/*_ablate_*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm12_sgdn_v2_b1_arm2_t99.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'ablate_arm|b1_arm2|TRUE_B1_WALL' "$d/results.txt" | tail -14 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
