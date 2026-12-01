# u/claude/p_loop08t3s: k_loop08t3's table rescored strictly (the user 12-01: "How are we measuring accuracy?"). The
# old score took the last integer of whatever was written, so a cut answer (no </think>, stopped at 4,096) could count
# when its last number matched by luck; the answer spaces are small (a variable's value, a mod-7 register, a short
# path length). looper 64e121c: acc = finished + thinking closed + right; acc_loose = the old score; per-item rows kept.
# Same adapters, items and seed as k_loop08t3 (01a2302d-cf01, copied to /mnt/md0/loop08/t3), on an R9700 under ROCm
# (moved from Kallista's queue 12-01): sampling on another GPU need not repeat the 4070 Ti's answers token for token.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper 0.8B thinking table, strict scoring"
d=$(labjob_dir)
labjob_code "looper" "$R"
S=/mnt/md0/loop08/t3
cat > $d/run.sh << EOS
set -uo pipefail
cd $R
PY="bash $R/bin/looper-env"; M=/mnt/md0/models/qwen3.5-0.8b
\$PY -m looper.evalgen --model \$M --loop $S/loop/adapter-400.safetensors --control $S/control/adapter-400.safetensors \
  --n 50 --steps 3,8 --max-new 4096 --batch 32 --out $d/table.json 2>&1 | grep --line-buffered -v -i "warn\|Loading weights\|falling back\|batch "
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 36h -- bash $d/run.sh > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a '  T[0-9]' $d/results.txt | cut -c1-200 | tr '\n' ';')"
labjob_end
exit $rc
