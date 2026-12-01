# u/claude/k_loop08n: nudging on the 0.8B thinking setup (the user 12-01: "let's test both the 'potential exit'
# scenarios, and the over-relaxation/momentum"), after k_loop08t (01a22f33-9082: its traces and loop adapter), loop-dev:
#   1 evalnudge on k_loop08t's loop adapter, 90 test tasks (3-16 steps), thinking on: T5 + the step distribution, T2,
#     LoopCD readout (omega 0.15 / 0.3 at T3 and T5), the simulated per-token exit (two taus from the adapter's own
#     steps, plain and nudged), fixed momentum 0.15 / 0.3 at every transition (inference only)
#   2 a loop adapter with a LEARNED per-pass momentum gate on the same traces (800 steps, as k_loop08t's loop)
#   3 its table (evalgen, the same 150 tasks as k_loop08t's table: T1..T5)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B nudging"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
PY=$HOME/venvs/loop/bin/python; M=/mnt/md0/models/qwen3.5-0.8b; D=/home/roger/lab-results/preview/01a22f33-9082-5a2a-cb09-e72cd4199c21
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
f() { grep --line-buffered -v -i "warn\|Loading weights\|falling back"; }
say() { echo "\$(date '+%F %T') \$*"; }
for x in \$D/traces.jsonl \$D/loop/adapter-800.safetensors; do test -f \$x || { say "missing \$x (k_loop08t not done?)"; exit 1; }; done
say nudge; \$PY -m looper.evalnudge --model \$M --loop \$D/loop/adapter-800.safetensors --n 30 --out $d/nudge.json 2>&1 | f
say momentum; \$PY -m looper.train --model \$M --traces \$D/traces.jsonl --out $d/mom --t-max 5 --steps 800 --batch 4 --accum 4 \\
  --max-len 4096 --eval-every 100000 --ckpt-every 800 --val 20 --momentum 2>&1 | f | grep --line-buffered '"step": [0-9]*00,\|done in\|Error'
say table; \$PY -m looper.evalgen --model \$M --loop $d/mom/adapter-800.safetensors --n 50 --steps 3,16 --out $d/table-mom.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 12h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'acc \|quantiles\|passes used\|missing\|done in\|Error' $d/results.txt | cut -c1-240 | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
