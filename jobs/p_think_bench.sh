# u/claude/p_think_bench: loop vs no-loop control with THINKING on trusted math (the user 12-02: "let's download and run
# those" / GSM8K-style contamination "should be OK as long as the problems require work"). On an R9700 (loop9b grant,
# bin/looper-env: ROCm, expandable segments off):
#   1 traces: the stock 0.8B thinks through 1,500 GSM8K train + 1,500 MATH train (levels 1-3) problems, 2 samples,
#     4,096-token cap; the shortest correct finished trace per problem is kept
#   2 the loop adapter (t_max 5) and 3 the no-loop control on those traces, 400 steps
#   4 generated answers on 300 GSM8K test + MATH-500 levels 1-3 (238) at T1, T2, T3, T5 and T1L, strict scoring
#   5 accuracy on the problems every run finished (looper.uncapped)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B thinking on GSM8K + MATH: loop vs control"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
PY="bash $R/bin/looper-env"; M=/mnt/md0/models/qwen3.5-0.8b
f() { grep --line-buffered -v -i "warn\|Loading weights\|falling back\|batch "; }
g() { grep --line-buffered '"step": [0-9]*00,\|done in\|Error\|core \['; }
say() { echo "\$(date '+%F %T') \$*"; }
say traces; \$PY -m looper.traces --model \$M --source gsm8k:train+math:train --n 1500 --samples 2 --max-new 4096 --batch 32 \
  --out $d/traces.jsonl 2>&1 | f
[ -s $d/traces.jsonl ] || { say "no traces"; exit 1; }
TR="--t-max 5 --steps 400 --batch 4 --accum 4 --max-len 4608 --max-tokens 4096 --eval-every 100000 --ckpt-every 400 --val 20"
say loop; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/loop \$TR 2>&1 | f | g
[ -f $d/loop/adapter-400.safetensors ] || { say "loop training failed"; exit 1; }
say control; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/control \$TR --control 2>&1 | f | g
say table; \$PY -m looper.evalgen --model \$M --loop $d/loop/adapter-400.safetensors --control $d/control/adapter-400.safetensors \
  --source gsm8k:test+math500 --n 300 --depths 1,2,3,5 --max-new 4096 --batch 32 --out $d/table.json 2>&1 | f
say uncapped; \$PY -m looper.uncapped $d/table.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 36h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'stock accuracy\|kept\|  T[0-9]\|items, \|  run\|failed\|done in\|Error' $d/results.txt | cut -c1-200 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
