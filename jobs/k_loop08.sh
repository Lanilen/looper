# u/claude/k_loop08: the looper on Kallista's 4070 Ti (loop-dev grant): first the wrapper's checks on CUDA (fla's Triton
# DeltaNet kernels), then a first loop adapter on Qwen3.5-0.8B (core 8-15, t_max 5) on the synthetic latent tasks
# (trace / path / machine, 3-10 steps, direct answers): the depth curve every 200 steps. The pipeline's first real run
# and an early look at the curve's shape on a small model (the 9B trains on perseus). The user 12-01: "start scoping the
# looper code on Kallista".
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
LOOPER_DEVICE=cuda $HOME/venvs/loop/bin/python tests/test_model.py 2>&1 | grep -v -i "warn\|Loading weights"
echo "checks exit \${PIPESTATUS[0]}"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/loop/bin/python -m looper.train --model /mnt/md0/models/qwen3.5-0.8b \
  --out $d/run --t-max 5 --steps 1500 --batch 8 --accum 2 --eval-every 250 --ckpt-every 500 --val 100 2>&1 | grep -v -i "warn\|Loading weights"
echo "train exit \${PIPESTATUS[0]}"
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 10h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'max |logit\|checks exit\|all checks\|depth curve\|done in\|train exit\|Error' $d/results.txt | cut -c1-400 | tr '\n' ';' | cut -c1-3000)"
labjob_end
exit $rc
