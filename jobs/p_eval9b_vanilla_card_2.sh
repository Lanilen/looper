# u/claude/p_eval9b_vanilla_card_2: Pure vanilla Qwen3.5-9B BF16 (T=1, no adapter) under official HF model-card settings
# on canary slices MMLU-Pro-32 (4096 cap, General Thinking t=1.0/pp=1.5) and HumanEvalFix-32 (3072 cap, Coding t=0.6/pp=0.0).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 vanilla Qwen3.5-9B official card settings: MMLU-Pro-32 + HumanEvalFix-32" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
RML=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
RH=/mnt/md0/evals/runs/q35_9b_hf_think_hefix32
mkdir -p "$RML" "$RH"

echo "$(date '+%F %T') === mmlu_pro/think-32 | vanilla_card (t=1.0, pp=1.5) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$RML/mmlu32_vanilla_card.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 \
  --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --T 1 --jobs 8

echo "$(date '+%F %T') === humanevalfix/think-32 | vanilla_card (t=0.6, pp=0.0) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$RH/hefix32_vanilla_card.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 \
  --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.0 --T 1 --jobs 8

echo "=== VANILLA CARD SUMMARY (PART 2) ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$RML/mmlu32_stock_T1.graded.jsonl" "$RML/mmlu32_vanilla_card.graded.jsonl" \
  "$RH/hefix32_stock_T1.graded.jsonl" "$RH/hefix32_vanilla_card.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_mmlu32/mmlu32_vanilla_card.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_hefix32/hefix32_vanilla_card.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
