# u/claude/k_dl_q35_08b: Qwen/Qwen3.5-0.8B (BF16 safetensors, 1.63 GiB, Apache-2.0) to Kallista md0: the dev model for the
# looper port on the 4070 Ti (same qwen3_5 layer pattern and MTP layer as the 9B; 24 layers, d 1024). The user 12-01:
# "feel free to download if needed" (the Qwen3-0.6B on md0 is the older Qwen3 arch, no DeltaNet).
set -uo pipefail
repo=Qwen/Qwen3.5-0.8B
dest=/mnt/md0/models/qwen3.5-0.8b
. ~/lab-jobs/lib/labjob.sh
labjob_begin "$repo" "$dest"
d=$(labjob_dir); mkdir -p "$dest"
HF=$HOME/miniconda3/envs/localcoder/bin/hf
labjob_run $HF download "$repo" --local-dir "$dest" > "$d/download.log" 2>&1
rc=$?
labjob_note summary "$(du -sb "$dest" 2>/dev/null | awk '{printf "%.2f GB", $1/1e9}'), $(ls "$dest" | tr '\n' ' ') exit $rc, revision $(cat $dest/.cache/huggingface/download/*.metadata 2>/dev/null | head -1)"
labjob_end
exit $rc
