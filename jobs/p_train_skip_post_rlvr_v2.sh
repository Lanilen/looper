# u/claude/p_train_skip_post_rlvr_v2: Fast (~15 min) frozen --skip-only SkipGateHead re-fit on the
# post-Dr.GRPO v2 9B champion (`rlvr_drgrpo_sgdn_v2/adapter-best.safetensors`).
# Uses proven logit-only supervision (AUROC ~0.89+) with </think>/EOS boundary exclusion,
# preserving Dr.GRPO v2 loop+LoRA+HaltingHead weights bit-for-bit, followed by evalsettle Pareto audit.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "frozen post-Dr.GRPO v2 SkipGateHead re-fit (--skip-only) + evalsettle Pareto ($MODEL_SLUG)" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
mkdir -p "$RUNS_DIR"

INIT_ADAPTER="$RUNS_DIR/rlvr_drgrpo_sgdn_v2/adapter-best.safetensors"
OUT_DIR="$RUNS_DIR/rlvr_drgrpo_sgdn_v2_skip"
SKIP_STEPS="${SKIP_STEPS:-200}"
mkdir -p "\$OUT_DIR"

echo "\$(date '+%F %T') === Re-fitting SkipGateHead (--skip-only, frozen Dr.GRPO v2) -> \$OUT_DIR ==="
bash ~/src/looper/bin/looper-env -m looper.train \
  --model "$MODEL_HF" \
  --init-adapter "\$INIT_ADAPTER" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --out "\$OUT_DIR" --t-max "$T_MAX" --shared-gdn \
  --skip-only --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 --halt-eps 0.05 \
  --ret-frac 0.0 --lam-kl 0.0 --skip-init-eval \
  --steps "\$SKIP_STEPS" --batch 1 --accum 4 \
  --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
  --eval-every 999999 --telemetry-every 50 --ckpt-every 100 --seed 101

echo "\$(date '+%F %T') === Post-Dr.GRPO v2 SkipGate Pareto & Settling Audit ==="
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
labjob_note summary "model=$MODEL_SLUG exit=$rc; $(grep -a 'CE by T:\|HaltingHead AUROC:\|SkipGateHead AUROC:\|pareto h=0.98' "$d/results.txt" | tail -14 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
