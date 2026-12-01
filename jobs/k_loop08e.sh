# u/claude/k_loop08e: the depth curve by program length of the 0.8B loop adapter (k_loop08 01a22edc) and its no-loop
# control (k_loop08c 01a22eea): steps 3-5 / 6-8 / 9-10 (trained range) and 11-13 / 14-16 (beyond), 60 items a task a
# bucket, T = 1..5 and T1L (loop-dev grant). The user 12-01: "as an early smoke test this is all very useful".
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B depth by length"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
for f in /home/roger/lab-results/preview/01a22edc-cd29-8810-1858-2f8a0d0c89e5/run/adapter-1500.safetensors /home/roger/lab-results/preview/01a22eea-f463-6dd3-f4ce-46f65b3cd8aa/run/adapter-1500.safetensors; do test -f \$f || { echo "missing \$f"; exit 1; }; done
cd $R && $HOME/venvs/loop/bin/python -m looper.evalcurve --model /mnt/md0/models/qwen3.5-0.8b --adapter /home/roger/lab-results/preview/01a22edc-cd29-8810-1858-2f8a0d0c89e5/run/adapter-1500.safetensors --adapter /home/roger/lab-results/preview/01a22eea-f463-6dd3-f4ce-46f65b3cd8aa/run/adapter-1500.safetensors --out $d/curve.json 2>&1 | grep -v -i "warn\|Loading weights"
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 10h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(cut -c1-200 $d/results.txt | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
