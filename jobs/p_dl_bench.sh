# u/claude/p_dl_bench: trusted benchmarks for the 0.8B loop tests (the user 12-02: "Great, let's download and run those",
# after our own puzzles turned out shortcut-able). To /mnt/md0/evals on perseus (Kallista pulls a copy;
# the Kallista submission sat behind its two Ti-held Windmill slots):
#   openai/gsm8k (MIT) main train + test; HuggingFaceH4/MATH-500 test.jsonl; EleutherAI/hendrycks_math (MIT) train
#   (training traces; MATH-500 is drawn from MATH test, so no overlap); lukaemon/bbh tracking_shuffled_objects 3/5/7.
# Packages into perseus ~/venvs/loop (Kallista's installed directly): reasoning-gym 0.1.25 (procedural tasks with difficulty knobs),
# math-verify 0.9.0 (answer equivalence for MATH).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "trusted benchmarks for looper" "/mnt/md0/evals"
d=$(labjob_dir)
HF=~/miniconda3/envs/localcoder/bin/hf; E=/mnt/md0/evals; mkdir -p $E
dl() { $HF download --repo-type dataset "$1" --revision "$2" --local-dir "$E/$3" "${@:4}" >> $d/download.log 2>&1 || echo "FAILED $1" >> $d/download.log; }
dl openai/gsm8k 740312add88f781978c0658806c59bc2815b9866 gsm8k --include "main/*"
dl HuggingFaceH4/MATH-500 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be math500
dl EleutherAI/hendrycks_math 21a5633873b6a120296cce3e2df9d5550074f4a3 hendrycks_math --include "*/train-*"
dl lukaemon/bbh 982bb89fd79532a8ac676a61fc42eb1aeec63f99 bbh --include "tracking_shuffled_objects_*"
~/venvs/loop/bin/pip install -q reasoning-gym==0.1.25 math-verify==0.9.0 >> $d/pip.log 2>&1; echo "perseus pip $?" >> $d/pip.log
labjob_note summary "$(grep -c FAILED $d/download.log) failed; $(cd $E && find gsm8k math500 hendrycks_math bbh -name '*.parquet' -o -name '*.jsonl' | wc -l) files; $(tail -2 $d/pip.log | tr '\n' ' ')"
labjob_end
