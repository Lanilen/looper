# u/claude/p_train_stage1_shared_gdn: Stage 1 Staged-Loop Anytime+NoRem+HaltHead+SkipGate with
# Single Committed GDN State (--shared-gdn --skip-drop-max 0.50) for exact B=1 vs B>1 parity on hybrid GDN models!
# Exact Stage-1 Champion recipe (60% v3+rg_chain + 40% traces9b + 25% KL retention, freeze-lora-steps=150,
# lr=3e-4, lora_lr=2e-5, 600 steps, SIGTERM-safe --resume) + detached HaltingHead & SkipGateHead.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "stage1 shared-GDN + skip-dropout anytime+ee+skip ($MODEL_SLUG)" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
mkdir -p "$RUNS_DIR"

LOOP_DIR="$RUNS_DIR/stage1_shared_gdn"
echo "\$(date '+%F %T') === Training Stage-1 Single-GDN + Skip-Dropout -> \$LOOP_DIR ==="
bash ~/src/looper/bin/looper-env -m looper.train \
  --model "$MODEL_HF" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --mix-source "v3+rg_chain" --trace-frac 0.40 --mix-batch 8 --tasks 1500 --val 60 --steps-range "4,9" \
  --out "\$LOOP_DIR" --t-max "$T_MAX" --depth-weights "$DEPTH_WEIGHTS" \
  --anytime --no-rem --halt-head --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 \
  --shared-gdn --skip-drop-max 0.50 \
  --freeze-lora-steps 150 --skip-init-eval --resume $EXTRA_ARCH_FLAGS \
  --steps "$STEPS" --batch "$BATCH" --accum "$ACCUM" \
  --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
  --lr 3e-4 --lora-lr 2e-5 \
  --lam-kl "$LAM_KL" --lam-stop "$LAM_STOP" --ret-frac "$RET_FRAC" \
  --eval-every 100 --telemetry-every 25 --ckpt-every 100 --seed 42

echo "\$(date '+%F %T') === Empirical Settling-Depth & SkipGate Audit ==="
bash ~/src/looper/bin/looper-env -m looper.evalsettle \
  --model "$MODEL_HF" --adapter "\$LOOP_DIR/adapter-$STEPS.safetensors" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --t-max "$T_MAX" --max-len "$MAX_LEN" --eps "0.05,0.02,0.10" \
  --out "\$LOOP_DIR/settle_audit.json"
cp "\$LOOP_DIR/settle_audit.json" "\$d/settle_audit.json"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "model=$MODEL_SLUG exit=$rc; $(grep -a 'depth curve:\|latent curve:\|CE by T:\|HaltingHead AUROC:\|SkipGateHead AUROC:\|\[all\|WARN' "$d/results.txt" | tail -12 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
