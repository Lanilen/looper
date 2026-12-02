# u/claude/p_loop08_earlyexit: 0.8B verification of the 3 early-exit architectural fixes on perseus (R9700, loop9b):
#   1. --anytime (fixed prev.detach() monotone hinge)
#   2. --no-rem  (drop remaining-passes conditioning so pass p is bit-identical across any exit depth T)
#   3. --halt-head (learned per-token early-exit head on detached core states, unlocking T=2 exits!)
# Apples-to-apples with p_loop08_diag1500 (1,500 steps, batch=16x1, v2+rg_chain, t_max=4, depth_weights 0.35/0.35/0.30).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B anytime + no-rem + learned HaltingHead verification"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > "$d/run.sh" << EOS
set -uo pipefail
cd "$R"
PY="bash $R/bin/looper-env"
M=/mnt/md0/models/qwen3.5-0.8b
f() { grep --line-buffered -v -i "warn\|Loading weights\|falling back"; }
say() { echo "\$(date '+%F %T') \$*"; }

say "unit tests (ROCm)"
LOOPER_DEVICE=cuda \$PY tests/test_model.py 2>&1 | f
rc_m=\${PIPESTATUS[0]}
[ \$rc_m -eq 0 ] || { say "test_model FAILED (\$rc_m)"; exit \$rc_m; }

say "train: anytime + no-rem + halt-head (1,500 steps)"
\$PY -m looper.train --model \$M --source v2+rg_chain --tasks 2500 --val 50 \
  --t-max 4 --depth-weights 0.35,0.35,0.30 --steps 1500 --batch 16 --accum 1 --max-len 1024 \
  --scale-ranks --lam-kl 0.10 --ret-frac 0.15 --lr 3e-4 --lora-lr 3e-5 \
  --anytime --lam-mono 0.8 --mono-rel 0.02 \
  --no-rem --halt-head --halt-hidden 64 --lam-halt 0.5 --halt-eps 0.05 \
  --eval-every 500 --telemetry-every 250 --ckpt-every 1500 \
  --out "$d/ee_loop" 2>&1 | f
[ -f "$d/ee_loop/adapter-1500.safetensors" ] || { say "training failed"; exit 1; }

say "evaldirect (held-out v2:test + rg_chain:test, n=200/task)"
\$PY -m looper.evaldirect --model \$M --source v2:test+rg_chain:test --n 200 \
  --adapter "$d/ee_loop/adapter-1500.safetensors" \
  --out "$d/direct.json" 2>&1 | f

say "evalescape (step-norm vs learned HaltingHead exit sweeps, max_depth=6)"
\$PY -m looper.evalescape --model \$M --source v2:test+rg_chain:test --n 200 --max-depth 6 \
  --adapter "$d/ee_loop/adapter-1500.safetensors" \
  --out "$d/escape.json" 2>&1 | f
say "done"
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 4h -- bash "$d/run.sh" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'all checks\|telemetry:\|^  all\|^  ce\|^  chain_sum\|trajectory_\|oracle_\|first_correct\|AUROC\|thr=\|tau=0.12\|done in\|FAILED' "$d/results.txt" | cut -c1-220 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
