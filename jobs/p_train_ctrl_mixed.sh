# u/claude/p_train_ctrl_mixed: Matched Mixed-Data Control T1L (~20 min, 600 steps, resumable)
# Exact same 60% v3+rg_chain + 40% traces9b + 25% KL retention mix as stage1_mixed_staged_ee,
# but depth-1 LoRA only (--control) to isolate recurrence vs data/LoRA capacity.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "stage1 matched mixed Control T1L ($MODEL_SLUG)" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
mkdir -p "$RUNS_DIR"

CTRL_DIR="$RUNS_DIR/stage1_ctrl_t1l_mixed"
echo "\$(date '+%F %T') === Training Matched Mixed Control T1L -> \$CTRL_DIR ==="
bash ~/src/looper/bin/looper-env -m looper.train \
  --model "$MODEL_HF" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --mix-source "v3+rg_chain" --trace-frac 0.40 --mix-batch 8 --tasks 1500 --val 60 --steps-range "4,9" \
  --out "\$CTRL_DIR" --control --resume --skip-init-eval $EXTRA_ARCH_FLAGS \
  --steps "$STEPS" --batch "$BATCH" --accum "$ACCUM" \
  --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
  --lr "$LR_CTRL" --lora-lr "$LR_CTRL" \
  --lam-kl "$LAM_KL" --lam-stop "$LAM_STOP" --ret-frac "$RET_FRAC" \
  --eval-every 150 --telemetry-every 50 --ckpt-every 150 --seed 42
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "model=$MODEL_SLUG exit=$rc; $(grep -a 'depth curve:\|latent curve:\|CE by T:' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
