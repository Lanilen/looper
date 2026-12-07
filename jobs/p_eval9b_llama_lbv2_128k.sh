# u/claude/p_eval9b_llama_lbv2_128k: Full 128K-context + 32K-output 9B Full-Kit eval on LongBench-v2
# (short-32 + medium-32, -c 163840, max_prompt_tokens=130000, max_new=32768, effort=medium, f16 KV).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit 128K-context LongBench-v2 eval (short-32 + medium-32, 32K output)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-fast" "$HOME/src/llama-loop-9b-fast"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
labjob_file pantheon_sidecar "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle/qwen35-9b-pantheon-v2.gguf"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export VK_DRIVER_FILES="$HOME/mesa/26.2/share/vulkan/icd.d/radeon_icd.x86_64.json"
export GGML_VK_SPIN_WAIT=2000
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?}) dev=$dev GGML_VK_SPIN_WAIT=$GGML_VK_SPIN_WAIT"

BIN="$HOME/src/llama-loop-9b-fast/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle/qwen35-9b-pantheon-v2.gguf"
HF="/mnt/md0/models/qwen3.5-9b"
R="/mnt/md0/evals/runs/q35_9b_llama_fullkit"
mkdir -p "$R/prompts"

COMMON_ARGS=(
  -m "$GGUF" -dev "$dev" -ngl 99 -c 163840 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 8
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85
  --pantheon "$PANT" --pantheon-effort medium --temp 0
)

echo "$(date '+%F %T') === 1/2: LongBench-v2 short-32 (128K ctx, 32768 cap, effort=medium) ==="
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b export-prompts \
  --set longbench_v2 --mode think --limit 32 --lb-length short --lb-max-ctx-chars 0 \
  --max-prompt-tokens 130000 --max-tokens 32768 --temp 0 --seed 42 \
  --model "$HF" --out "$R/prompts/lbv2_s32_128k.jsonl"
"$BIN/llama-pantheon-eval" "${COMMON_ARGS[@]}" \
  --prompts "$R/prompts/lbv2_s32_128k.jsonl" --out "$R/lbv2_s32_128k_think_med.jsonl"
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b grade \
  --set longbench_v2 --mode think --limit 32 --lb-length short --lb-max-ctx-chars 0 \
  --raw "$R/lbv2_s32_128k_think_med.jsonl" --out "$R/lbv2_s32_128k_think_med.graded.jsonl" --jobs 4

echo "$(date '+%F %T') === 2/2: LongBench-v2 medium-32 (128K ctx, 32768 cap, effort=medium) ==="
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b export-prompts \
  --set longbench_v2 --mode think --limit 32 --lb-length medium --lb-max-ctx-chars 0 \
  --max-prompt-tokens 130000 --max-tokens 32768 --temp 0 --seed 42 \
  --model "$HF" --out "$R/prompts/lbv2_m32_128k.jsonl"
"$BIN/llama-pantheon-eval" "${COMMON_ARGS[@]}" \
  --prompts "$R/prompts/lbv2_m32_128k.jsonl" --out "$R/lbv2_m32_128k_think_med.jsonl"
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b grade \
  --set longbench_v2 --mode think --limit 32 --lb-length medium --lb-max-ctx-chars 0 \
  --raw "$R/lbv2_m32_128k_think_med.jsonl" --out "$R/lbv2_m32_128k_think_med.graded.jsonl" --jobs 4
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 24h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_llama_fullkit/lbv2_{s32,m32}_128k_think_med.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'LLAMA_EVAL9B_SUMMARY' "$d/results.txt" | tail -4 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
