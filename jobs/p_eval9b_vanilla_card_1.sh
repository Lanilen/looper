# u/claude/p_eval9b_vanilla_card_1: Pure vanilla Qwen3.5-9B BF16 (T=1, no adapter) under official HF model-card settings
# on canary slices GSM8K-48 (2048 cap) and MATH-500-32 (4096 cap): General Thinking (temp=1.0, top_p=0.95, top_k=20, pp=1.5).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 vanilla Qwen3.5-9B official card settings: GSM8K-48 + MATH-32" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
RG=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
RM=/mnt/md0/evals/runs/q35_9b_hf_think_math32
mkdir -p "$RG" "$RM"

echo "$(date '+%F %T') === gsm8k/think-48 | vanilla_card (t=1.0, pp=1.5) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm48_vanilla_card.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 \
  --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --T 1 --jobs 8

echo "$(date '+%F %T') === math500/think-32 | vanilla_card (t=1.0, pp=1.5) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set math500 --mode think --backend hf --model "$M" \
  --out "$RM/math32_vanilla_card.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 \
  --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --T 1 --jobs 8

echo "=== VANILLA CARD SUMMARY (PART 1) ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$RG/gsm48_stock_T1.graded.jsonl" "$RG/gsm48_vanilla_card.graded.jsonl" \
  "$RM/math32_stock_T1.graded.jsonl" "$RM/math32_vanilla_card.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm48_vanilla_card.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_math32/math32_vanilla_card.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
