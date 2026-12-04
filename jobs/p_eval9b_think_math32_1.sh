# u/claude/p_eval9b_think_math32_1: Greedy (temp=0) Think-mode MATH-500 (32 items, 4096 cap)
# Baselines: stock_T1 and matched ctrl_T1L_mixed (~22 min total).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 think MATH-32 greedy: stock_T1 + ctrl_T1L_mixed" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
CTRL=/mnt/md0/looper-runs/qwen35-9b/stage1_ctrl_t1l_mixed/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_think_math32
mkdir -p "$R"

run_arm() {
  local tag="$1"; shift
  echo "$(date '+%F %T') === math500/think-32 | $tag ==="
  bash ~/src/looper/bin/looper-env eval/eval9b.py run \
    --set math500 --mode think --backend hf --model "$M" \
    --out "$R/math32_${tag}.jsonl" \
    --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 "$@"
}

run_arm stock_T1        --T 1
run_arm ctrl_T1L_mixed  --adapter "$CTRL" --hf-mode control --T 1

echo "=== MATH-32 THINK SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/math32_*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_math32/math32_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
