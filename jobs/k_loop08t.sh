# u/claude/k_loop08t: the 0.8B with THINKING on (the user 12-01: "08B does have thinking ... give it a whack with thinking
# on just to see what the table looks like and if the thinking is indeed shortened. 9B is still the real test"), on the
# 4070 Ti (loop-dev grant), after the Inkling A/B:
#   1 the generation checks (the cache path = HF greedy, untrained T=3 = T=1, batches, control)
#   2 self-distilled traces: the stock 0.8B thinks through 400 train-split tasks a kind (3-10 steps), 2 samples, the
#     shortest correct trace kept (+ the stock accuracy / thinking length)
#   3 a loop adapter on the traces (t_max 5) and 4 the no-loop control on the same traces, 800 steps each
#   5 the table: generated answers on 150 test tasks (3-16 steps): accuracy and thinking tokens at T1..T5 and T1L
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B thinking"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
PY=$HOME/venvs/loop/bin/python; M=/mnt/md0/models/qwen3.5-0.8b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
f() { grep -v -i "warn\|Loading weights\|falling back"; }
say() { echo "\$(date '+%F %T') \$*"; }
say checks; \$PY tests/test_generate.py 2>&1 | f; [ \${PIPESTATUS[0]} = 0 ] || { say "generate checks FAILED"; exit 1; }
say traces; \$PY -m looper.traces --model \$M --out $d/traces.jsonl --n 400 --samples 2 --max-new 3072 --batch 32 2>&1 | f
[ -s $d/traces.jsonl ] || { say "no traces"; exit 1; }
say loop; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/loop --t-max 5 --steps 800 --batch 4 --accum 4 \
  --max-len 4096 --eval-every 100000 --ckpt-every 800 --val 20 2>&1 | f | grep -v '"step": [0-9]*[1-9]0,\|"step": [0-9]*[1-9]20,' 
say control; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/control --t-max 5 --steps 800 --batch 4 \
  --accum 4 --max-len 4096 --eval-every 100000 --ckpt-every 800 --val 20 --control 2>&1 | f | grep -v '"step": [0-9]*[1-9]0,\|"step": [0-9]*[1-9]20,'
say table; \$PY -m looper.evalgen --model \$M --loop $d/loop/adapter-800.safetensors --control $d/control/adapter-800.safetensors \
  --n 50 --steps 3,16 --max-new 3072 --batch 32 --out $d/table.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 10h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'match HF\|checks passed\|FAILED\|stock accuracy\|kept\|done in\|  T[0-9]\|acc \|Error' $d/results.txt | cut -c1-260 | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
