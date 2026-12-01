# u/claude/p_dl_q35: Qwen/Qwen3.5-9B (BF16 safetensors, 4 shards, 19.33 GB, revision c2022362) to perseus md0: the base
# for the looped 9B if the distill Q4 baseline confirms the Q8 one (the user 12-01: "If the final quant test confirms,
# guess we stick to qwen 3.5. we'll need the original 16, and you can delete the 3.8 distill").
set -uo pipefail
repo=Qwen/Qwen3.5-9B
rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a
dest=/mnt/md0/models/qwen3.5-9b
. ~/lab-jobs/lib/labjob.sh
labjob_begin "$repo@$rev" "$dest"
d=$(labjob_dir); mkdir -p "$dest"
labjob_run ~/miniconda3/envs/localcoder/bin/hf download "$repo" --revision "$rev" --local-dir "$dest" > "$d/download.log" 2>&1
rc=$?
labjob_note summary "$(du -sb "$dest" 2>/dev/null | awk '{printf "%.2f GB", $1/1e9}'), $(ls "$dest" | tr '\n' ' ') exit $rc"
labjob_end
exit $rc
