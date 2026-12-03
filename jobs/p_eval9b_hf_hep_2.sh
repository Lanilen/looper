# u/claude/p_eval9b_hf_hep_2: Bite-sized (~25 min) HumanEval+ Direct (ctrl_T1L_mixed + loop_T4_halt050)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 direct eval: HumanEval+ (ctrl_T1L_mixed + loop_T4_halt050)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
CTRL=/mnt/md0/looper-runs/qwen35-9b/stage1_ctrl_t1l_mixed/adapter-600.safetensors
LOOP=/mnt/md0/looper-runs/qwen35-9b/stage1_mixed_staged_ee/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_direct
mkdir -p "$R"

run_arm() {
  local set_="$1" tag="$2"; shift 2
  echo "$(date '+%F %T') === $set_ | $tag ==="
  bash ~/src/looper/bin/looper-env eval/eval9b.py run \
    --set "$set_" --mode direct --backend hf --model "$M" \
    --out "$R/${set_}_${tag}.jsonl" \
    --samples 1 --par 8 --max-tokens 1024 --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8 "$@"
}

if [ -f "$CTRL" ]; then
  run_arm humanevalp ctrl_T1L_mixed --adapter "$CTRL" --hf-mode control --T 1
fi
run_arm humanevalp loop_T4_halt050  --adapter "$LOOP" --hf-mode loop --T 4 --halt-thr 0.50

echo "=== HUMANEVAL+ DIRECT SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/humanevalp_*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_direct/humanevalp_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
