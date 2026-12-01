# u/claude/p_gen_check: is generation sane on ROCm? (12-02: p_think_bench's stock traces got 29/3000 right, median
# thinking at the 4,096 cap). On the free R9700 (loop9b), two arms, LOOPER_SHIFT_CONV=1 (the default on ROCm, which
# patches the decode-time conv update) and 0 (transformers' own conv): tests/test_generate.py (looper's cache path vs
# HF generate, greedy) and tests/gen_sample.py (16 GSM8K test items sampled as the trace stage does, 4,096 cap).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper ROCm generation check"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
cd $R
for sc in 1 0; do
  echo "===== LOOPER_SHIFT_CONV=\$sc"
  LOOPER_SHIFT_CONV=\$sc bash bin/looper-env tests/test_generate.py 2>&1 | grep -v -i "warn\|Loading weights\|falling back"
  LOOPER_SHIFT_CONV=\$sc bash bin/looper-env tests/gen_sample.py 2>&1 | grep -v -i "warn\|Loading weights\|falling back"
done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 6h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a '=====\|first diff\|passed\|sampled\|Error\|assert' $d/results.txt | cut -c1-300 | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
