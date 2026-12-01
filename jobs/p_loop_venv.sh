# u/claude/p_loop_venv: looper's venv on perseus (~/venvs/loop: torch 2.15.0+rocm7.14, transformers 5.24.1, fla 0.6.0)
# so the 0.8B jobs can run on a free R9700 (the user 12-01: "move the queued 0.8B jobs to perseus" / "test that it runs
# first"). Installs packages only, opens no GPU.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "looper venv on perseus"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_run bash $HOME/src/looper/env/setup-venv-rocm.sh > $d/setup.log 2>&1
rc=$?
labjob_note summary "exit $rc; $(tail -6 $d/setup.log | tr '\n' ';')"
labjob_end
exit $rc
