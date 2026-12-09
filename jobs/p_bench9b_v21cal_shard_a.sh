# u/claude/p_bench9b_v21cal_shard_a: 9B Full-Kit v2.1 Calibrated (pre=0.20, onset=0.40) — Final-400 Q4 (MATH+GSM) then Full BF16 (MATH-500 500 @ 32K + MBPP+ 378 @ 16K)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit v2.1 Calibrated Shard A: Q4 Final-400 (MATH+GSM) + Full BF16 (MATH-500 500 + MBPP+ 378)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-BF16.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-v2-thr" "$HOME/src/llama-loop-9b-v2-thr"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
labjob_file pantheon_sidecar "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1-cal.gguf"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
export VK_DRIVER_FILES="$HOME/mesa/26.2/share/vulkan/icd.d/radeon_icd.x86_64.json"
export GGML_VK_SPIN_WAIT=2000
export GGML_VK_FLOPS_PER_SUBMIT=100000000
export GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?}) dev=$dev"

BIN="$HOME/src/llama-loop-9b-v2-thr/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

GGUF_Q4="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
GGUF_BF16="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-BF16.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1-cal.gguf"

PDIR_RES="/mnt/md0/models/qwen3.5-0.8b/final_2x2_32k/prompts"
ODIR_Q4="/mnt/md0/evals/runs/q35_9b_final_400_32k/out_v21_cal"
PDIR_FULL="/mnt/md0/evals/runs/q35_9b_official_bf16/prompts"
ODIR_BF16="/mnt/md0/evals/runs/q35_9b_official_bf16/out_bf16"
mkdir -p "$ODIR_Q4" "$ODIR_BF16"

run_eval() {
  local gguf=$1 ctx=$2 maxnew=$3 pin=$4 pout=$5 label=$6
  echo "$(date '+%F %T') === $label ==="
  "$BIN/llama-pantheon-eval" \
    -m "$gguf" -dev "$dev" -ngl 99 -c "$ctx" -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
    --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
    --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
    --pantheon "$PANT" --pantheon-effort medium --temp 0 \
    --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
    --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
    --max-new "$maxnew" --prompts "$pin" --out "$pout"
}

# Phase 1: Final-400 Q4_K_XL calibrated (MATH-500 100 @ 32K, GSM8K 100 @ 16K)
run_eval "$GGUF_Q4" 34816 32768 "$PDIR_RES/col4_math500_32k.jsonl" "$ODIR_Q4/fullkit_v21cal_math500_32k.jsonl" "Q4 Final-400 v2.1-cal: math500 (100, 32K)"
run_eval "$GGUF_Q4" 20480 16384 "$PDIR_RES/col4_gsm8k_32k.jsonl"   "$ODIR_Q4/fullkit_v21cal_gsm8k_16k.jsonl"   "Q4 Final-400 v2.1-cal: gsm8k (100, 16K)"

# Phase 2: Full BF16 calibrated (MATH-500 500 @ 32K, MBPP+ 378 @ 16K)
run_eval "$GGUF_BF16" 34816 32768 "$PDIR_FULL/full_math500_32k.jsonl" "$ODIR_BF16/bf16_v21cal_math500_32k.jsonl" "BF16 FULL v2.1-cal: math500 (500, 32K)"
run_eval "$GGUF_BF16" 20480 16384 "$PDIR_FULL/full_mbpp_16k.jsonl"    "$ODIR_BF16/bf16_v21cal_mbpp_16k.jsonl"    "BF16 FULL v2.1-cal: mbpp (378, 16K)"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 90m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -aE '===|\[pantheon-eval\] done' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
