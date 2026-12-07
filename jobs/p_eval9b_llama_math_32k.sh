# u/claude/p_eval9b_llama_math_32k: Uncapped 32K-output 9B Full-Kit eval on GSM8K-32 & MATH-32
# (Qwen3.5-9B-UD-Q4_K_XL + qwen35-9b-loop-drgrpo-v2.gguf + qwen35-9b-pantheon-v2.gguf, effort=medium, -c 65536, f16 KV).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit 32K-output eval (llama-pantheon-eval): GSM8K-32 + MATH-32" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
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
  -m "$GGUF" -dev "$dev" -ngl 99 -c 65536 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 8
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85
  --pantheon "$PANT" --pantheon-effort medium --temp 0
)

echo "$(date '+%F %T') === 1/2: GSM8K-32 (32768 cap, effort=medium) ==="
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b export-prompts \
  --set gsm8k --mode think --limit 32 --max-tokens 32768 --temp 0 --seed 42 \
  --model "$HF" --out "$R/prompts/gsm32_32k.jsonl"
"$BIN/llama-pantheon-eval" "${COMMON_ARGS[@]}" \
  --prompts "$R/prompts/gsm32_32k.jsonl" --out "$R/gsm32_32k_med.jsonl"
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b grade \
  --set gsm8k --mode think --limit 32 \
  --raw "$R/gsm32_32k_med.jsonl" --out "$R/gsm32_32k_med.graded.jsonl" --jobs 4

echo "$(date '+%F %T') === 2/2: MATH-32 (32768 cap, effort=medium) ==="
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b export-prompts \
  --set math500 --mode think --limit 32 --max-tokens 32768 --temp 0 --seed 42 \
  --model "$HF" --out "$R/prompts/math32_32k.jsonl"
"$BIN/llama-pantheon-eval" "${COMMON_ARGS[@]}" \
  --prompts "$R/prompts/math32_32k.jsonl" --out "$R/math32_32k_med.jsonl"
bash ~/src/looper/bin/looper-env -m looper.llama_eval9b grade \
  --set math500 --mode think --limit 32 \
  --raw "$R/math32_32k_med.jsonl" --out "$R/math32_32k_med.graded.jsonl" --jobs 4
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_llama_fullkit/{gsm32,math32}_32k_med.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'LLAMA_EVAL9B_SUMMARY' "$d/results.txt" | tail -4 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
