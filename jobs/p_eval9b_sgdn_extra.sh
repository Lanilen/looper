# u/claude/p_eval9b_sgdn_extra: Extra-domain closure & accuracy verification of stage1_shared_gdn/adapter-600.safetensors
# on MMLU-Pro-32 (14 categories, 4096 cap) and HumanEvalFix-32 (coding, 3072 cap):
# both Quality Mode (halt098+o015) and Fast Mode (skip70/t95+halt098+o015).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 extra-domain check: stage1_shared_gdn on MMLU-Pro-32 + HumanEvalFix-32" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn/adapter-600.safetensors
RML=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
RH=/mnt/md0/evals/runs/q35_9b_hf_think_hefix32
mkdir -p "$RML" "$RH"

echo "$(date '+%F %T') === mmlu_pro/think-32 | sgdn_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$RML/mmlu32_sgdn_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === mmlu_pro/think-32 | sgdn_skip70_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$RML/mmlu32_sgdn_skip70_t95_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.70 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === humanevalfix/think-32 | sgdn_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$RH/hefix32_sgdn_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === humanevalfix/think-32 | sgdn_skip70_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$RH/hefix32_sgdn_skip70_t95_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.70 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "=== EXTRA DOMAINS SHARED_GDN SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$RML/mmlu32_stock_T1.graded.jsonl" \
  "$RML/mmlu32_s1_champ_h98_o015.graded.jsonl" \
  "$RML/mmlu32_sgdn_h98_o015.graded.jsonl" \
  "$RML/mmlu32_sgdn_skip70_t95_h98_o015.graded.jsonl" \
  "$RH/hefix32_stock_T1.graded.jsonl" \
  "$RH/hefix32_loop_T4_halt098_o015.graded.jsonl" \
  "$RH/hefix32_sgdn_h98_o015.graded.jsonl" \
  "$RH/hefix32_sgdn_skip70_t95_h98_o015.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_mmlu32/mmlu32_sgdn_*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_hefix32/hefix32_sgdn_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -10 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
