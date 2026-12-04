# u/claude/p_train_skip_frozen_s1: Fast (~10 min) Pass-0 SkipGateHead training on 100%-FROZEN Stage-1 champion
# (`stage1_mixed_staged_ee/adapter-600.safetensors`: 75.0% GSM8K-48, 53.1% MATH-500-32).
# Zero backbone backward -> preserves Stage-1 weights bit-for-bit while adding a ~0.90 AUROC T=1 SkipGateHead!
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "frozen Stage-1 + native Pass-0 SkipGateHead ($MODEL_SLUG)" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
mkdir -p "$RUNS_DIR"

INIT_ADAPTER="$RUNS_DIR/stage1_mixed_staged_ee/adapter-$STEPS.safetensors"
OUT_DIR="$RUNS_DIR/stage1_champion_skip"
SKIP_STEPS="${SKIP_STEPS:-200}"

echo "\$(date '+%F %T') === Training Frozen-Stage-1 SkipGateHead -> \$OUT_DIR (steps=\$SKIP_STEPS) ==="
bash ~/src/looper/bin/looper-env -m looper.train \
  --model "$MODEL_HF" \
  --init-adapter "\$INIT_ADAPTER" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --out "\$OUT_DIR" --t-max "$T_MAX" \
  --skip-only --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 --halt-eps 0.05 \
  --ret-frac 0.0 --lam-kl 0.0 --resume --skip-init-eval \
  --steps "\$SKIP_STEPS" --batch 1 --accum 4 \
  --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
  --eval-every 999999 --telemetry-every 50 --ckpt-every 100 --seed 101

echo "\$(date '+%F %T') === Frozen-Stage-1 SkipGate Pareto & Gamma Audit ==="
bash ~/src/looper/bin/looper-env -m looper.evalsettle \
  --model "$MODEL_HF" --adapter "\$OUT_DIR/adapter-\$SKIP_STEPS.safetensors" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --t-max "$T_MAX" --max-len "$MAX_LEN" --eps "0.05,0.02,0.10" \
  --out "\$OUT_DIR/settle_audit.json"
cp "\$OUT_DIR/settle_audit.json" "\$d/settle_audit.json"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "model=$MODEL_SLUG exit=$rc; $(grep -a 'CE by T:\|HaltingHead AUROC:\|SkipGateHead AUROC:\|pareto ' "$d/results.txt" | tail -12 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
