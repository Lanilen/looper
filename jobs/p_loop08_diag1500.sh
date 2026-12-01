# u/claude/p_loop08_diag1500: 1,500-step 0.8B mechanical check on perseus (R9700, loop9b).
# Compares a fully-converged 1-pass control against joint full_loop and fixed --anytime (prev.detach()):
#   1. control:      T1L 1-pass LoRA at standalone lr (lora_lr=1e-4) -- strong converged baseline
#   2. full_loop:    joint loop (lr=3e-4, lora_lr=3e-5, balanced depth weights 0.35,0.35,0.30)
#   3. anytime_loop: same + --anytime (CE+KL at every depth 2..4 + detached monotone hinge 2%, lam_mono=0.8)
# Uses batch=16 x accum=1 (effective batch 16, ~4.5 GiB VRAM on 32 GiB R9700) on v2+rg_chain (2,500/task = 7,500 items).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B 1500-step check: converged control vs full_loop vs fixed anytime"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > "$d/run.sh" << EOS
set -uo pipefail
cd "$R"
PY="bash $R/bin/looper-env"
M=/mnt/md0/models/qwen3.5-0.8b
f() { grep --line-buffered -v -i "warn\|Loading weights\|falling back"; }
say() { echo "\$(date '+%F %T') \$*"; }

COMMON="--model \$M --source v2+rg_chain --tasks 2500 --val 50 --t-max 4 --depth-weights 0.35,0.35,0.30 --steps 1500 --batch 16 --accum 1 --max-len 1024 --scale-ranks --lam-kl 0.10 --ret-frac 0.15 --eval-every 500 --telemetry-every 250 --ckpt-every 1500"

say "arm 1/3: control (converged T1L, lora_lr=1e-4)"
\$PY -m looper.train \$COMMON --out "$d/control" --control --lr 3e-4 --lora-lr 1e-4 2>&1 | f
[ -f "$d/control/adapter-1500.safetensors" ] || { say "control failed"; exit 1; }

say "arm 2/3: full_loop (lr=3e-4, lora_lr=3e-5)"
\$PY -m looper.train \$COMMON --out "$d/full_loop" --lr 3e-4 --lora-lr 3e-5 2>&1 | f
[ -f "$d/full_loop/adapter-1500.safetensors" ] || { say "full_loop failed"; exit 1; }

say "arm 3/3: anytime_loop (fixed prev.detach monotone hinge)"
\$PY -m looper.train \$COMMON --out "$d/anytime_loop" --lr 3e-4 --lora-lr 3e-5 --anytime --lam-mono 0.8 --mono-rel 0.02 2>&1 | f
[ -f "$d/anytime_loop/adapter-1500.safetensors" ] || { say "anytime_loop failed"; exit 1; }

say "evaldirect (held-out v2:test + rg_chain:test, n=200/task)"
\$PY -m looper.evaldirect --model \$M --source v2:test+rg_chain:test --n 200 \
  --adapter "$d/control/adapter-1500.safetensors" \
  --adapter "$d/full_loop/adapter-1500.safetensors" \
  --adapter "$d/anytime_loop/adapter-1500.safetensors" \
  --out "$d/direct.json" 2>&1 | f
say "done"
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 4h -- bash "$d/run.sh" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'arm \|telemetry:\|^  all\|^  ce\|^  pointer\|^  machine\|^  chain_sum\|WARN\|failed\|done in' "$d/results.txt" | cut -c1-220 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
