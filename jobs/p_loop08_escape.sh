# u/claude/p_loop08_escape: Measure per-pass step norms, oracle settle/escape points, flips, and simulated step-norm
# early-exit distributions (median/mean/p90/max) on anytime_loop and full_loop from p_loop08_diag1500 (01a233d9).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
SRC=$HOME/lab-results/preview/01a233d9-db97-75af-db46-424f6748417d
labjob_begin "looper 0.8B escape-point & step-norm analysis (anytime_loop vs full_loop)"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > "$d/run.sh" << EOS
set -uo pipefail
cd "$R"
PY="bash $R/bin/looper-env"
M=/mnt/md0/models/qwen3.5-0.8b
\$PY -m looper.evalescape --model \$M --source v2:test+rg_chain:test --n 200 --max-depth 6 \
  --adapter "$SRC/anytime_loop/adapter-1500.safetensors" \
  --adapter "$SRC/full_loop/adapter-1500.safetensors" \
  --out "$d/escape.json" 2>&1 | grep --line-buffered -v -i "warn\|Loading weights\|falling back"
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 1h -- bash "$d/run.sh" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a '=== \|trajectory_\|oracle_\|first_correct\|tau=' "$d/results.txt" | cut -c1-200 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
