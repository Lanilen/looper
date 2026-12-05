# u/claude/p_rlvr_9b_drgrpo_pilot: Dr.GRPO v2 verifiable-reward RL pilot on 9B Stage-1 Champion (steps 0->10, MATH L1-3)
# Pure binary 0/1 verifiable reward, unbiased Dr.GRPO fixed-length norm, frozen base+HaltingHead+SkipGateHead,
# G=8 x P=2 (rollout_batch=8), chunked LM-head log-probs + CPU stem cache for 32 GiB R9700 safety.
# Uses MATH Levels 1-3 where 9B closes 25-48% within 3072 tokens (maximum Dr.GRPO group-variance sweet spot;
# L4-5 median is 8K-15K tokens and yields 0/16 closed at 3072).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Dr.GRPO v2 pilot (steps 0->10, MATH L1-3, pure 0/1 reward, G=8)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
INIT=/mnt/md0/looper-runs/qwen35-9b/stage1_champion_skip/adapter-200.safetensors
OUT=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_l123
mkdir -p "$OUT"

echo "$(date '+%F %T') === 9B Dr.GRPO v2 pilot (steps -> 10, MATH L1-3) ==="
bash ~/src/looper/bin/looper-env -m looper.rlvr \
  --model "$M" \
  --init-adapter "$INIT" \
  --out "$OUT" \
  --eval-root /mnt/md0/evals \
  --levels 1,2,3 \
  --steps 10 --eval-every 10 --save-every 1 \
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
cp -f /mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_l123/rlvr_summary.json "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'RLVR_EVAL|GRPO step' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
