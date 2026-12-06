# u/claude/p_rlvr_9b_drgrpo_sgdn_v2_40: Resume 9B Dr.GRPO v2 on stage1_shared_gdn_v2 (steps 20->40, MATH L1-3).
# Step 10->20 jumped MATH-32 strict 40.6%->50.0% (+9.4pp, any 53.1%, closed +15.6pp) at kl=0.0012 & lora_share=0.1826.
# Auto-resumes from rlvr_drgrpo_sgdn_v2/rlvr_state.pt + adapter-latest.safetensors (Stage-1 v2 reference kept exact).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Dr.GRPO v2 on stage1_shared_gdn_v2 resume (steps 20->40, MATH L1-3, pure 0/1 reward)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
INIT=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn_v2/adapter-600.safetensors
OUT=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2
mkdir -p "$OUT"

echo "$(date '+%F %T') === Resuming 9B Dr.GRPO v2 on stage1_shared_gdn_v2 (steps 20 -> 40, MATH L1-3) ==="
bash ~/src/looper/bin/looper-env -m looper.rlvr \
  --model "$M" \
  --init-adapter "$INIT" \
  --out "$OUT" \
  --eval-root /mnt/md0/evals \
  --levels 1,2,3 \
  --steps 40 --eval-every 10 --save-every 1 \
  --prompts-per-step 2 --group-size 8 --rollout-batch 8 \
  --T 3 --eval-T 4 --eval-halt-thr 0.98 --eval-omega 0.15 \
  --max-new 3072 --eval-max-math 4096 --eval-max-gsm 2048 --eval-batch 8 \
  --n-math500 32 --n-gsm8k 32 \
  --rollout-temp 0.7 --lr 2e-5 --beta-kl 0.05 --norm-len 1024 \
  --lm-chunk 512 --max-lora-share 0.35 --defrag-gib 27.5 \
  --skip-step0-eval --seed 42 --device cuda
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp -f /mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2/rlvr_summary.json "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'RLVR_EVAL|GRPO step' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
