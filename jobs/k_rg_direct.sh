# u/claude/k_rg_direct: loop vs no-loop control on trusted direct-answer tasks (the user 12-02: "let's download and run
# those", after our puzzles turned out shortcut-able). Reasoning Gym chain_sum / string_manipulation /
# family_relationships (looper.bench.RG; 2,000 train items a task, splits 10M seeds apart; shortcut floors 2 / 29 / 29%),
# the same settings as the first direct smoke (k_loop08: 1,500 steps, batch 8 x 2, t_max 5). Then teacher-forced exact
# match at T1..T5 and T1L on 300 test items a task + BIG-Bench Hard tracking_shuffled_objects (3/5/7, 750 items).
# On the 4070 Ti (loop-dev grant).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B direct answers on Reasoning Gym + BBH: loop vs control"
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
TR="--source rg --tasks 2000 --val 50 --t-max 5 --steps 1500 --batch 8 --accum 2 --max-len 1024 --eval-every 500 --ckpt-every 1500"
say loop; \$PY -m looper.train --model \$M --out $d/loop \$TR 2>&1 | f | g
say control; \$PY -m looper.train --model \$M --out $d/control \$TR --control 2>&1 | f | g
say eval; \$PY -m looper.evaldirect --model \$M --adapter $d/loop/adapter-1500.safetensors --adapter $d/control/adapter-1500.safetensors \
  --source rg:test+bbh_track --n 300 --out $d/direct.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 36h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a '^  \|failed\|done in\|Error' $d/results.txt | cut -c1-200 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
