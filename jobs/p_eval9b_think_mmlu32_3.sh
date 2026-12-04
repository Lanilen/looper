# u/claude/p_eval9b_think_mmlu32_3: Greedy (temp=0) Think-mode MMLU-Pro (32 stratified items across all 14 categories, 4096 cap)
# Stage-1 Champion Fast Mode: T=4 + SkipGateHead (0.70/0.95) + HaltingHead (0.98) + LoopCD (omega=0.15).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 think MMLU-Pro-32 greedy: Stage-1 champion Fast Mode (skip70/t95 + halt098 + omega=0.15)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
CHAMP=/mnt/md0/looper-runs/qwen35-9b/stage1_champion_skip/adapter-200.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
mkdir -p "$R"

echo "$(date '+%F %T') === mmlu_pro/think-32 | s1_champ_skip70_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$R/mmlu32_s1_champ_skip70_t95_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$CHAMP" --hf-mode loop --T 4 --skip-thr 0.70 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "=== MMLU-PRO-32 THINK SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R"/mmlu32_*.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_mmlu32/mmlu32_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
