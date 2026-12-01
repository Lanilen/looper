# u/claude/p_nudge_bench: the nudges again, on trusted math (the user 12-02: "the nudges probably never had a chance
# when the shortcuts were the path. Let's requeue the nudges with proper tests"). On p_think_bench's loop adapter
# (t_max 5, trained on GSM8K + MATH thinking traces), the same 300 GSM8K test + 238 MATH-500 (levels 1-3) items as its
# table, thinking on, 4,096-token cap, strict scoring. Waits (holding no card) for that adapter, then on an R9700:
#   T5 plain (the base every variant is compared with, item by item: wins / losses and an exact sign test)
#   LoopCD readout 0.15 at T3 and T5; simulated per-token exits at two step thresholds, plain / +cd0.15 / +aitken0.3;
#   fixed momentum 0.15; the doubling momentum 0.01/0.02/0.04/0.08 (0.15 as 1+2+4+8); the per-token Aitken readout 0.3
# then the accuracy on the items every variant finished (looper.uncapped).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
A=$HOME/lab-results/preview/01a2315d-db37-710d-7a31-0de509f41638
labjob_begin "looper 0.8B nudges on GSM8K + MATH (p_think_bench's loop adapter)"
d=$(labjob_dir)
labjob_code "looper" "$R"
for i in $(seq 1 2880); do       # up to 48 h
  [ -f $A/loop/adapter-400.safetensors ] && break
  grep -q "no traces\|training failed" $A/results.txt 2>/dev/null && { echo "p_think_bench failed"; break; }
  sleep 60
done
[ -f $A/loop/adapter-400.safetensors ] || { labjob_note summary "no adapter from p_think_bench"; labjob_end; exit 1; }
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
PY="bash $R/bin/looper-env"; M=/mnt/md0/models/qwen3.5-0.8b
f() { grep --line-buffered -v -i "warn\|Loading weights\|falling back\|batch "; }
say() { echo "\$(date '+%F %T') \$*"; }
say nudge; \$PY -m looper.evalnudge --model \$M --loop $A/loop/adapter-400.safetensors --source gsm8k:test+math500 --n 300 \
  --max-new 4096 --batch 32 --variants T3+cd0.15,T5+cd0.15,exit,T5+mom0.15,T5+dbl,T5+aitken0.3 --out $d/nudge.json 2>&1 | f
say uncapped; \$PY -m looper.uncapped $d/nudge.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 36h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a '^  [Te][0-9x]\|vs T5\|passes used\|items, \|Error' $d/results.txt | cut -c1-160 | tr '\n' ';' | cut -c1-3800)"
labjob_end
exit $rc
