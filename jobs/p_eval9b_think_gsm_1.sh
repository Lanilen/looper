# u/claude/p_eval9b_think_gsm_1: Greedy (temp=0) Think-mode LoopCD triage on GSM8K (48 items, ~20 min)
# Compares Stock T=1 vs Loop T=4 vs Loop T=4 + LoopCD omega=0.15 on accuracy & thinking-token compression.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 think GSM8K-48 greedy: stock_T1 vs loop_T4 vs loop_T4_omega015" "/mnt/md0/models/qwen3.5-9b"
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

run_arm() {
  local tag="$1"; shift
  echo "$(date '+%F %T') === gsm8k/think-48 | $tag ==="
  bash ~/src/looper/bin/looper-env eval/eval9b.py run \
    --set gsm8k --mode think --backend hf --model "$M" \
    --out "$R/gsm48_${tag}.jsonl" \
    --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 "$@"
}

run_arm stock_T1          --T 1
run_arm loop_T4           --adapter "$LOOP" --hf-mode loop --T 4
run_arm loop_T4_omega015  --adapter "$LOOP" --hf-mode loop --T 4 --omega 0.15

echo "=== GSM8K-48 THINK PARTIAL SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/gsm48_*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm48_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
