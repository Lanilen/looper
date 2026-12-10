# u/claude/p_train9b_gdn_gates: Train 768 per-head GDNHeadGates for 9B shared_gdn Looper + export Pantheon v2.1 GGUF
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "Train 768 GDNHeadGates for Qwen3.5-9B Pantheon v2.1" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_file loop_adapter "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?})"
export PYTHONPATH="$HOME/src/looper:$HOME/src/pantheon:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=""

bash "$HOME/src/looper/bin/looper-env" "$HOME/src/looper/scripts/train_gdn_gates_9b.py" \
  --model /mnt/md0/models/qwen3.5-9b \
  --adapter /mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors \
  --cases /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/gdn_gate_cases.json \
  --bundle /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle \
  --out-gguf /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1-gates.gguf \
  --T 3 --steps 30 --lr 0.25 --init-alpha 0.50 --l2-reg 0.005
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 30m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -aE 'val baselines|step |GDN_GATES_9B_DONE|Traceback|Error' "$d/results.txt" | tail -n 10 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
