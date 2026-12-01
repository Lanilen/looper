# u/claude/k_gencheck: looper's generation check alone (loop-dev grant): where batched greedy texts part from HF's,
# ours against HF's own left-padded batch (k_loop08t 01a22f21 failed: unbatched exact, batch 4 parted on 2/4).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
R=$HOME/src/looper
labjob_begin "looper generate check"
d=$(labjob_dir)
labjob_code "looper" "$R"
labjob_run card run --task loop-dev --max-wait 2h -- bash -c "cd $R && $HOME/venvs/loop/bin/python tests/test_generate.py" > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'first diff\|HF batch\|passed\|Error' $d/results.txt | cut -c1-300 | tr '\n' ';')"
labjob_end
exit $rc
