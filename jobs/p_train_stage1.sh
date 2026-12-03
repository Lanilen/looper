# u/claude/p_train_stage1: Parameterized Stage 1 loop + matched T1L control + settling-depth audit.
# Configured via MODEL_CFG (default: configs/qwen35-9b.env). Works for Qwen3.5-9B, Qwen 4 4B, etc.
# Runs strictly inside `card run --task loop9b` on perseus via bin/looper-env.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "stage1 loop + T1L control + settle audit ($MODEL_SLUG)" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
mkdir -p "$RUNS_DIR"

# 1. Merge sharded traces if combined file not yet built (exclude *.state.jsonl!)
if [ ! -s "$TRACES_JSONL" ]; then
  mkdir -p "\$(dirname "$TRACES_JSONL")"
  ~/venvs/loop/bin/python - << 'PY'
import glob, os
pat = os.environ.get("TRACES_SHARD_GLOB", "$TRACES_SHARD_GLOB")
out = "$TRACES_JSONL"
files = sorted(f for f in glob.glob(pat) if not f.endswith(".state.jsonl"))
assert files, f"No trace shards matched {pat}"
n = 0
with open(out, "w") as fout:
    for fn in files:
        for line in open(fn):
            if line.strip():
                fout.write(line)
                n += 1
print(f"Merged {len(files)} shards -> {out} ({n} traces)", flush=True)
PY
fi
echo "\$(date '+%F %T') traces ready: \$(wc -l < "$TRACES_JSONL") lines"

# 2. Unit test sanity check on granted ROCm GPU
LOOPER_DEVICE=cuda bash ~/src/looper/bin/looper-env tests/test_model.py

# 3. Matched No-Loop Control (T1L, converged LoRA LR, same 80 held-out val traces)
CTRL_DIR="$RUNS_DIR/stage1_ctrl_t1l"
if [ -f "\$CTRL_DIR/adapter-$STEPS.safetensors" ]; then
  echo "\$(date '+%F %T') === Skipping Control T1L (already finished: \$CTRL_DIR/adapter-$STEPS.safetensors) ==="
else
  echo "\$(date '+%F %T') === Training Control T1L -> \$CTRL_DIR ==="
  bash ~/src/looper/bin/looper-env -m looper.train \
    --model "$MODEL_HF" --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
    --out "\$CTRL_DIR" --control --resume $EXTRA_ARCH_FLAGS \
    --steps "$STEPS" --batch "$BATCH" --accum "$ACCUM" \
    --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
    --lr "$LR_CTRL" --lora-lr "$LR_CTRL" \
    --lam-kl "$LAM_KL" --lam-stop "$LAM_STOP" --ret-frac "$RET_FRAC" \
    --eval-every 200 --telemetry-every 50 --ckpt-every 150 --seed 42
fi

# 4. Anytime + NoRem + HaltingHead Loop (resumable every 100 steps)
LOOP_DIR="$RUNS_DIR/stage1_anytime_ee"
if [ -f "\$LOOP_DIR/adapter-$STEPS.safetensors" ]; then
  echo "\$(date '+%F %T') === Skipping Loop training (already finished: \$LOOP_DIR/adapter-$STEPS.safetensors) ==="
else
  echo "\$(date '+%F %T') === Training Anytime+NoRem+HaltHead Loop -> \$LOOP_DIR ==="
  bash ~/src/looper/bin/looper-env -m looper.train \
    --model "$MODEL_HF" --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
    --out "\$LOOP_DIR" --t-max "$T_MAX" --depth-weights "$DEPTH_WEIGHTS" \
    --anytime --no-rem --halt-head --resume $EXTRA_ARCH_FLAGS \
    --steps "$STEPS" --batch "$BATCH" --accum "$ACCUM" \
    --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
    --lr "$LR_GATE" --lora-lr "$LR_LORA" \
    --lam-kl "$LAM_KL" --lam-stop "$LAM_STOP" --ret-frac "$RET_FRAC" \
    --eval-every 100 --telemetry-every 50 --ckpt-every 100 --seed 42
fi

# 5. Empirical settling-depth distribution audit (Geometric vs Shifted Poisson vs NegBin vs Gamma)
echo "\$(date '+%F %T') === Empirical Settling-Depth Audit ==="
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
labjob_note summary "model=$MODEL_SLUG exit=$rc; $(grep -a 'depth curve:\|CE by T:\|HaltingHead AUROC:\|\[all' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
