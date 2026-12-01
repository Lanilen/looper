# u/claude/p_dl_distill: empero-ai/Qwen3.8-9B-Distill (BF16 safetensors, 17.98 GB, Apache-2.0, revision 0934f3d2) to
# perseus md0, the base for the looped 9B (the user 12-01: "Once a model's chosen, get it on Perseus please").
# Full-parameter distill of Qwen3.5-9B (same qwen3_5 arch, MTP layer present but untouched since the base: recalibrated
# in the recipe). The whole repo: one safetensors + tokenizer + configs.
set -uo pipefail
repo=empero-ai/Qwen3.8-9B-Distill
rev=0934f3d2327ff2df2197495278c4c46ae5a56bd9
dest=/mnt/md0/models/qwen3.8-9b-distill
. ~/lab-jobs/lib/labjob.sh
labjob_begin "$repo@$rev" "$dest"
d=$(labjob_dir); mkdir -p "$dest"
labjob_run ~/miniconda3/envs/localcoder/bin/hf download "$repo" --revision "$rev" --local-dir "$dest" > "$d/download.log" 2>&1
rc=$?
labjob_note summary "$(du -sb "$dest" 2>/dev/null | awk '{printf "%.2f GB", $1/1e9}'), $(ls "$dest" | tr '\n' ' ') exit $rc"
labjob_end
exit $rc
