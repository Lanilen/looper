# u/claude/p_eval9b_think_hefix_4: Greedy (temp=0) Think-mode HumanEvalFix-32 (~25 min)
# Tests the GSM8K-48 champion arm (75.0%, +14.6 pp, 2.84 passes): HaltingHead (0.98) + LoopCD (omega=0.15).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 think HumanEvalFix-32 greedy: loop_T4 + halt098 + LoopCD omega=0.15" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
LOOP=/mnt/md0/looper-runs/qwen35-9b/stage1_mixed_staged_ee/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_think_hefix32
mkdir -p "$R"

echo "$(date '+%F %T') === humanevalfix/think-32 | loop_T4_halt098_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$R/hefix32_loop_T4_halt098_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 --temp 0 --jobs 8 \
  --adapter "$LOOP" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "=== HUMANEVALFIX-32 THINK SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/hefix32_*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_hefix32/hefix32_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -10 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
