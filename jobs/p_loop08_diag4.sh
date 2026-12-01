# u/claude/p_loop08_diag4: 0.8B mechanical verification & 4-arm loop-opening diagnostic on perseus (R9700, loop9b).
# Runs after fixing REVIEW.md defects (supervised answer-tail KL, name-based no-wd on pass/rem gates, separate grad
# clipping, LoopCD prefill/think_mask gating, aligned macro-block coda LoRA, scaled ranks, anytime prev.detach).
# Steps:
#   1. GPU unit tests (tests/test_model.py + tests/test_generate.py) on ROCm.
#   2. 4 arms on shortcut-free direct tasks (v2: pointer + machine_v2, plus rg_chain: bare-answer chain_sum),
#      600 steps each, t_max=4, scaled 0.8B ranks (lora_rank=4, entry/mixer_rank=32), ret_frac=0.15:
#        - control:     T1L 1-pass LoRA baseline
#        - pure_loop:   zero LoRA (WorkspaceEntry + Mixer ONLY) -- acid test of recurrence
#        - staged_loop: LoRA frozen first 250 steps, then unfrozen
#        - full_loop:   fixed KL + separate clip + scaled ranks + 10:1 gate:LoRA LR
#   3. evaldirect on held-out v2:test + rg_chain:test with full per-depth accuracy, CE, and gate/logit forensics.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B 4-arm mechanical diagnostic (post-review fixes)"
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
\$PY tests/test_generate.py 2>&1 | f
rc_g=\${PIPESTATUS[0]}
[ \$rc_g -eq 0 ] || { say "test_generate FAILED (\$rc_g)"; exit \$rc_g; }

COMMON="--model \$M --source v2+rg_chain --tasks 1500 --val 50 --t-max 4 --steps 600 --batch 8 --accum 2 --max-len 1024 --scale-ranks --lam-kl 0.10 --ret-frac 0.15 --eval-every 300 --telemetry-every 100 --ckpt-every 600"

say "arm 1/4: control (T1L)"
\$PY -m looper.train \$COMMON --out "$d/control" --control --lr 2e-4 --lora-lr 2e-5 2>&1 | f
[ -f "$d/control/adapter-600.safetensors" ] || { say "control failed"; exit 1; }

say "arm 2/4: pure_loop (zero LoRA)"
\$PY -m looper.train \$COMMON --out "$d/pure_loop" --no-lora --lr 2e-4 2>&1 | f
[ -f "$d/pure_loop/adapter-600.safetensors" ] || { say "pure_loop failed"; exit 1; }

say "arm 3/4: staged_loop (LoRA frozen 250 steps)"
\$PY -m looper.train \$COMMON --out "$d/staged_loop" --lr 2e-4 --lora-lr 2e-5 --freeze-lora-steps 250 2>&1 | f
[ -f "$d/staged_loop/adapter-600.safetensors" ] || { say "staged_loop failed"; exit 1; }

say "arm 4/4: full_loop (joint, fixed KL + separate clip + 10:1 LR)"
\$PY -m looper.train \$COMMON --out "$d/full_loop" --lr 2e-4 --lora-lr 2e-5 2>&1 | f
[ -f "$d/full_loop/adapter-600.safetensors" ] || { say "full_loop failed"; exit 1; }

say "evaldirect (held-out v2:test + rg_chain:test)"
\$PY -m looper.evaldirect --model \$M --source v2:test+rg_chain:test --n 200 \
  --adapter "$d/control/adapter-600.safetensors" \
  --adapter "$d/pure_loop/adapter-600.safetensors" \
  --adapter "$d/staged_loop/adapter-600.safetensors" \
  --adapter "$d/full_loop/adapter-600.safetensors" \
  --out "$d/direct.json" 2>&1 | f
say "done"
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 4h -- bash "$d/run.sh" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'all checks\|generate checks\|arm \|telemetry:\|^  all\|^  ce\|^  pointer\|^  machine\|^  chain_sum\|WARN\|failed\|FAILED\|done in' "$d/results.txt" | cut -c1-220 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
