# u/claude/p_loop_diag: which kernel breaks looper training on an R9700 (the user 12-01: "Yes, debug it", after
# p_loop_check 01a230c6 found NaN in a padded forward, then hipErrorLaunchFailure and a MIOpen bf16 conv failure).
# tests/rocm_diag.py once per backend switch, each in its own process (a GPU fault only ends that one), 10 min each:
# default (fla Triton + MIOpen conv) with PyTorch's expandable segments off and on (they failed to map memory on
# ROCm in the first try), then LOOPER_SHIFT_CONV=1, LOOPER_NO_FLA=1, both (segments off).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper ROCm diagnosis on an R9700"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
for cfg in "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \\
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False LOOPER_SHIFT_CONV=1" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False LOOPER_NO_FLA=1" \\
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False LOOPER_SHIFT_CONV=1 LOOPER_NO_FLA=1"; do
  echo "===== \${cfg:-default}"
  env \$cfg timeout 600 bash $R/bin/looper-env tests/rocm_diag.py 2>&1 | grep -av "Loading weights\|frame #\|^ *$\|falling back\|warn_once\|HIPCachingAllocator" | grep -a "^\[\|^  \|Error\|error\|NaN\|nan" | cut -c1-220 | head -30
  echo "exit \${PIPESTATUS[0]}"
done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 2h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -av '^ *$' $d/results.txt | cut -c1-170 | tr '\n' ';' | cut -c1-4000)"
labjob_end
exit $rc
