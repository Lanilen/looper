# u/claude/p_dl_taco: Download likaixin/TACO-verified taco_verified.json (~1.9 GB, MIT) to /mnt/md0/looper-train/taco_verified
# (owner explicit go 2026-12-02; missed by *.parquet glob in p_dl_9b_kit).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "download TACO-verified taco_verified.json (~1.9 GB)"
d=$(labjob_dir)
HF=$HOME/miniconda3/envs/localcoder/bin/hf
"$HF" download --repo-type dataset likaixin/TACO-verified --local-dir /mnt/md0/looper-train/taco_verified --include "taco_verified.json" > "$d/download.log" 2>&1
rc=$?
sz=$(du -sh /mnt/md0/looper-train/taco_verified 2>/dev/null | cut -f1)
labjob_note summary "rc=$rc size=$sz"
labjob_end
exit $rc
