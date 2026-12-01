# u/claude/p_loop_check: does looper run on an R9700 under ROCm before the 0.8B jobs move there (the user 12-01: "test
# that it runs first before changing the queue"). In a loop9b grant, through bin/looper-env (the granted card only):
#   1 the device, fla's Triton kernels import; 2 tests/test_model.py on the GPU (stock logits at T=1, untrained adapter
#   at every T, grads, save/load); 3 tests/test_generate.py (cached decoding = HF's); 4 20 training steps, plain and
#   --anytime, on k_loop08t3's traces (peak memory, s/step vs the 4070 Ti's ~5.7); 5 a tiny generated table.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper ROCm check on an R9700"
d=$(labjob_dir)
labjob_code "looper" "$R"
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
E="bash $R/bin/looper-env"; M=/mnt/md0/models/qwen3.5-0.8b; T=/mnt/md0/loop08/t3/traces.jsonl
say() { echo "\$(date '+%F %T') \$*"; }
f() { grep --line-buffered -v -i "Loading weights\|falling back\|batch "; }
say device; \$E -c "import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0)); import fla, fla.ops.gated_delta_rule; print('fla', fla.__version__)" 2>&1 | tail -3
say test_model; LOOPER_DEVICE=cuda \$E tests/test_model.py 2>&1 | tail -8
say test_generate; \$E tests/test_generate.py 2>&1 | tail -6
TR="--model \$M --traces \$T --t-max 5 --steps 30 --batch 4 --accum 4 --max-len 4608 --max-tokens 4096 --eval-every 100000 --ckpt-every 30 --val 20"
say train plain; \$E -m looper.train \$TR --out $d/plain 2>&1 | f | grep --line-buffered "core\|Error\|done in\|step 0" | cut -c1-200
tail -1 $d/plain/log.jsonl
say train anytime; \$E -m looper.train \$TR --anytime --out $d/any 2>&1 | f | grep --line-buffered "core\|Error\|done in" | cut -c1-200
tail -1 $d/any/log.jsonl | cut -c1-400
say evalgen; \$E -m looper.evalgen --model \$M --loop $d/any/adapter-30.safetensors --n 4 --steps 3,5 --max-new 512 --batch 12 --depths 1,3 2>&1 | f | tail -4
say done
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 2h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -av '^ *$' $d/results.txt | cut -c1-160 | tail -40 | tr '\n' ';' | cut -c1-3500)"
labjob_end
exit $rc
