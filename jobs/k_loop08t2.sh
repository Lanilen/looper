# u/claude/k_loop08t2: the 0.8B with THINKING on, redone, and the nudging tests on it (the user 12-01: "give it a whack
# with thinking on ... see if the thinking is indeed shortened" and "test both the 'potential exit' scenarios, and the
# over-relaxation/momentum"). k_loop08t (01a22f33-9082) failed: at 3-10 steps and a 3,072 cap the stock 0.8B was 13%
# right (median thinking = the cap), 232 traces kept (no path tasks), and training ran out of memory (fixed: chunked
# losses). Now 3-7 steps, a 4,096 cap. On the 4070 Ti (loop-dev grant), in order:
#   1 traces: 600 train tasks a kind, 2 samples, the shortest correct kept
#   2 the loop adapter (t_max 5) and 3 the no-loop control on them, 800 steps each
#   4 the table: 150 test tasks (3-8 steps), accuracy and thinking at T1..T5 and T1L
#   5 evalnudge on the loop adapter (90 tasks): LoopCD readout, the simulated exit, fixed momentum
#   6 a learned-momentum adapter on the same traces and 7 its table
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B thinking + nudging"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
PY=$HOME/venvs/loop/bin/python; M=/mnt/md0/models/qwen3.5-0.8b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
f() { grep --line-buffered -v -i "warn\|Loading weights\|falling back"; }
g() { grep --line-buffered '"step": [0-9]*00,\|done in\|Error\|core \['; }
say() { echo "\$(date '+%F %T') \$*"; }
TR="--t-max 5 --steps 800 --batch 4 --accum 4 --max-len 4608 --eval-every 100000 --ckpt-every 800 --val 20"
say traces; \$PY -m looper.traces --model \$M --out $d/traces.jsonl --n 600 --samples 2 --max-new 4096 --steps 3,7 --batch 32 2>&1 | f
[ -s $d/traces.jsonl ] || { say "no traces"; exit 1; }
say loop; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/loop \$TR 2>&1 | f | g
[ -f $d/loop/adapter-800.safetensors ] || { say "loop training failed"; exit 1; }
say control; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/control \$TR --control 2>&1 | f | g
say table; \$PY -m looper.evalgen --model \$M --loop $d/loop/adapter-800.safetensors --control $d/control/adapter-800.safetensors \
  --n 50 --steps 3,8 --max-new 4096 --batch 32 --out $d/table.json 2>&1 | f
say nudge; \$PY -m looper.evalnudge --model \$M --loop $d/loop/adapter-800.safetensors --n 30 --steps 3,8 --max-new 4096 \
  --out $d/nudge.json 2>&1 | f
say momentum; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/mom \$TR --momentum 2>&1 | f | g
say table-mom; \$PY -m looper.evalgen --model \$M --loop $d/mom/adapter-800.safetensors --n 50 --steps 3,8 --max-new 4096 \
  --batch 32 --out $d/table-mom.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 12h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'stock accuracy\|kept\|  T[0-9]\|acc \|quantiles\|passes used\|failed\|done in\|Error' $d/results.txt | cut -c1-240 | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
