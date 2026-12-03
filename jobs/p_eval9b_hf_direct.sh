# u/claude/p_eval9b_hf_direct: Apples-to-apples PyTorch BF16 Direct-mode evaluation of
# Qwen3.5-9B on HumanEvalFix (164) + HumanEval+ (164):
#   Stock T=1  vs  Control T1L (adapter-600)  vs  Mixed Staged-Loop (T=2, T=3, T=4, T=4+HaltHead)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 direct eval: Stock vs Control T1L vs Mixed Staged-Loop T2-T4+Halt (HumanEvalFix + HumanEval+)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
CTRL=/mnt/md0/looper-runs/qwen35-9b/stage1_ctrl_t1l/adapter-600.safetensors
LOOP=/mnt/md0/looper-runs/qwen35-9b/stage1_mixed_staged_ee/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_direct
mkdir -p "$R"

run_arm() {
  local set_="$1" tag="$2"; shift 2
  echo "=== $set_ | $tag ==="
  bash ~/src/looper/bin/looper-env eval/eval9b.py run \
    --set "$set_" --mode direct --backend hf --model "$M" \
    --out "$R/${set_}_${tag}.jsonl" \
    --samples 1 --par 8 --max-tokens 1024 --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8 "$@"
}

for s in humanevalfix humanevalp; do
  run_arm "$s" stock_T1             --T 1
  run_arm "$s" ctrl_T1L             --adapter "$CTRL" --hf-mode control --T 1
  run_arm "$s" loop_T2              --adapter "$LOOP" --hf-mode loop --T 2
  run_arm "$s" loop_T3              --adapter "$LOOP" --hf-mode loop --T 3
  run_arm "$s" loop_T4              --adapter "$LOOP" --hf-mode loop --T 4
  run_arm "$s" loop_T4_halt050      --adapter "$LOOP" --hf-mode loop --T 4 --halt-thr 0.50
done

echo "=== FULL DIRECT SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_direct/*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -12 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
