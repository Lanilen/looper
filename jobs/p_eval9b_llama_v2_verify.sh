# u/claude/p_eval9b_llama_v2_verify: Full 32-item GSM8K-32 (2K cap) parity & speed verification of llama-loop-9b-v2
# (9-op zero-intermediate mul_mat GDN feat + on-GPU boundary snap pool + F16C L3-resident Pantheon +
# 4-thread CCX OpenMP + FP16 loop weights + skip outside think + direct greedy argmax + tuned R9700 VK env).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit llama-loop-9b-v2 speed & parity verify (GSM8K-32, 2K cap)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
labjob_file pantheon_sidecar "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle/qwen35-9b-pantheon-v2.gguf"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export VK_DRIVER_FILES="$HOME/mesa/26.2/share/vulkan/icd.d/radeon_icd.x86_64.json"
export GGML_VK_SPIN_WAIT=2000
export GGML_VK_FLOPS_PER_SUBMIT=100000000
export GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?}) dev=$dev"

BIN="$HOME/src/llama-loop-9b-v2/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle/qwen35-9b-pantheon-v2.gguf"
R="/mnt/md0/evals/runs/q35_9b_llama_fullkit"

echo "$(date '+%F %T') === Run llama-loop-9b-v2 (9B Full-Kit, effort=medium, GSM8K-32 2K) ==="
"$BIN/llama-pantheon-eval" \
  -m "$GGUF" -dev "$dev" -ngl 99 -c 8192 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 8 \
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
  --pantheon "$PANT" --pantheon-effort medium --temp 0 \
  --prompts "$R/prompts/gsm32_2k.jsonl" --out "$R/gsm32_2k_v2_med.jsonl"

echo "$(date '+%F %T') === Grade GSM8K-32 (llama-loop-9b-v2) ==="
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b grade \
  --set gsm8k --mode think --limit 32 \
  --raw "$R/gsm32_2k_v2_med.jsonl" --out "$R/gsm32_2k_v2_med.graded.jsonl" --jobs 4
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 2h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_llama_fullkit/gsm32_2k_v2_med.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'LLAMA_EVAL9B_SUMMARY' "$d/results.txt" | tail -4 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
