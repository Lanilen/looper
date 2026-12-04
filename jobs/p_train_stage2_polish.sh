# u/claude/p_train_stage2_polish: Stage-2 Deep-Recurrence Polish + Pass-0 T=1 SkipGateHead + Watchdog.
# Starts from verified Stage-1 Mixed Staged-Loop (`stage1_mixed_staged_ee/adapter-600.safetensors`),
# shifts depth weights deeper (0.25/0.35/0.40), hardens latent tasks (steps 5..10), uses 10:1 gate:LoRA LR
# (1e-4 / 1e-5) with stronger KL retention (lam_kl=0.12), trains Pass-0 SkipGateHead (with coda_lora=True labels),
# and enforces an automatic val-CE + lora_logit_share<=0.25 watchdog.
# Resumable + SIGTERM-safe; runs on a single R9700 (`card run --task loop9b`).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "stage2 polish + SkipGateHead + watchdog ($MODEL_SLUG)" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
mkdir -p "$RUNS_DIR"

INIT_ADAPTER="$RUNS_DIR/stage1_mixed_staged_ee/adapter-$STEPS.safetensors"
OUT_DIR="$RUNS_DIR/stage2_polish_skip"
S2_STEPS="${S2_STEPS:-300}"

echo "\$(date '+%F %T') === Stage-2 Polish + SkipGateHead -> \$OUT_DIR (init=\$INIT_ADAPTER, steps=\$S2_STEPS) ==="
bash ~/src/looper/bin/looper-env -m looper.train \
  --model "$MODEL_HF" \
  --init-adapter "\$INIT_ADAPTER" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --mix-source "v3+rg_chain" --trace-frac 0.50 --mix-batch 8 --tasks 2000 --val 60 --steps-range "5,10" \
  --out "\$OUT_DIR" --t-max "$T_MAX" --depth-weights "0.25,0.35,0.40" \
  --anytime --no-rem --halt-head --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 \
  --patience 2 --max-lora-share 0.25 --resume --skip-init-eval \
  --steps "\$S2_STEPS" --batch "$BATCH" --accum "$ACCUM" \
  --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
  --lr 1e-4 --lora-lr 1e-5 \
  --lam-kl 0.12 --lam-stop "$LAM_STOP" --ret-frac "$RET_FRAC" \
  --eval-every 100 --telemetry-every 25 --ckpt-every 100 --seed 101

BEST="\$OUT_DIR/adapter-best.safetensors"
if [ ! -f "\$BEST" ]; then
  BEST="\$OUT_DIR/adapter-\$S2_STEPS.safetensors"
fi
echo "\$(date '+%F %T') === Stage-2 Settling-Depth & SkipGate Pareto Audit (\$BEST) ==="
bash ~/src/looper/bin/looper-env -m looper.evalsettle \
  --model "$MODEL_HF" --adapter "\$BEST" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --t-max "$T_MAX" --max-len "$MAX_LEN" --eps "0.05,0.02,0.10" \
  --out "\$OUT_DIR/settle_audit.json"
cp "\$OUT_DIR/settle_audit.json" "\$d/settle_audit.json"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "model=$MODEL_SLUG exit=$rc; $(grep -a 'depth curve:\|latent curve:\|WATCHDOG\|CE by T:\|HaltingHead AUROC:\|SkipGateHead AUROC:\|pareto ' "$d/results.txt" | tail -14 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
