# u/claude/k_loop08a: the anytime + monotone loss as an arm of the 0.8B exit tests (the user 12-01: "might be worth it",
# after reading Vnswz/Qwen3.8-9B-Loop6-Adapter). Same traces and settings as k_loop08t3 (01a2302d-cf01), but every
# depth 2..T is a readout (CE + KL each) and each depth's CE must beat 0.98 x the one before (depth 1 = stock;
# lam_mono 0.8; looper --anytime). Then the same table and nudge/exit tests as k_loop08t3's loop adapter, to compare.
# Plus past 5 passes (the user 12-01: "see if you can include ... whether going past 5 loops is worth it (they ran 6)"):
# the t_max-5 adapter's table also at T6, T7 (extrapolation: the last pass slot reused), and a second anytime adapter
# trained with t_max 7: its table T1..T7. The user: "Might be able to determine it from curves": the per-pass gains
# of Vnswz's own curve halve every pass (fit on passes 2-5 predicts the 6th exactly), so the 6/7 rows here check a
# prediction fitted on T1..T5; the 7-pass exit test was dropped (the slowest part, answered by the curve).
# Queued behind k_loop08t3 on the 4070 Ti (loop-dev grant).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B anytime + monotone arm, 5 and 7 passes"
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
TR="--t-max 5 --steps 400 --batch 4 --accum 4 --max-len 4608 --max-tokens 4096 --eval-every 100000 --ckpt-every 400 --val 20"
cp $HOME/lab-results/preview/01a22f83-e5e1-85be-05d8-8962859575c4/traces.jsonl $d/traces.jsonl
say anytime; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/any \$TR --anytime 2>&1 | f | g
[ -f $d/any/adapter-400.safetensors ] || { say "anytime training failed"; exit 1; }
say table; \$PY -m looper.evalgen --model \$M --loop $d/any/adapter-400.safetensors --n 50 --steps 3,8 --max-new 4096 \
  --batch 32 --depths 1,2,3,4,5,6,7 --out $d/table.json 2>&1 | f
say anytime7; \$PY -m looper.train --model \$M --traces $d/traces.jsonl --out $d/any7 \$TR --anytime --t-max 7 2>&1 | f | g
if [ -f $d/any7/adapter-400.safetensors ]; then
  say table7; \$PY -m looper.evalgen --model \$M --loop $d/any7/adapter-400.safetensors --n 50 --steps 3,8 --max-new 4096 \
    --batch 32 --out $d/table7.json 2>&1 | f
else say "anytime7 training failed"; fi
say nudge; \$PY -m looper.evalnudge --model \$M --loop $d/any/adapter-400.safetensors --n 30 --steps 3,8 --max-new 4096 \
  --out $d/nudge.json 2>&1 | f
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 36h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a '  T[0-9]\|acc \|quantiles\|passes used\|failed\|done in\|Error' $d/results.txt | cut -c1-240 | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
