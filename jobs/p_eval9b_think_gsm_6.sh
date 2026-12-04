# u/claude/p_eval9b_think_gsm_6: Surgical ablation (~28 min) on greedy Think GSM8K-48:
# halt-thr 0.98 + FLAT omega 0.15 (separates early-exit T=2 effect from zeroing omega at T=2).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 think GSM8K-48 greedy: halt-thr 0.98 + flat omega 0.15 ablation" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
LOOP=/mnt/md0/looper-runs/qwen35-9b/stage1_mixed_staged_ee/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
mkdir -p "$R"

echo "$(date '+%F %T') === gsm8k/think-48 | loop_T4_halt098_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$R/gsm48_loop_T4_halt098_o015.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$LOOP" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "=== GSM8K-48 THINK SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/gsm48_*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm48_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -12 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
