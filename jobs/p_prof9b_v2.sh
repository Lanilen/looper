# u/claude/p_prof9b_v2: Micro-profile 9B Full-Kit per-phase decode latency on R9700
# Arm 1: Stock 9B Q4_K_XL (no loop, no pantheon) -> true hardware ceiling tok/s
# Arm 2: Full-Kit baseline (llama-loop-9b-v2 + LLAMA_LOOP_PROFILE=1 + GGML_VK_SPIN_WAIT=2000)
# Arm 3: Full-Kit + tuned R9700 Vulkan env (FLOPS_PER_SUBMIT, ALLOW_GRAPHICS_QUEUE, transfer_queue, SUBALLOC)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit microsecond phase profiler on R9700 (llama-loop-9b-v2)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
export VK_DRIVER_FILES="$HOME/mesa/26.2/share/vulkan/icd.d/radeon_icd.x86_64.json"
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?}) dev=$dev"

BIN="$HOME/src/llama-loop-9b-v2/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle/qwen35-9b-pantheon-v2.gguf"
P2="$d/gsm2.jsonl"
head -n 2 /mnt/md0/evals/runs/q35_9b_llama_fullkit/prompts/gsm32_2k.jsonl > "$P2"

echo "=== ARM 1: STOCK Q4_K_XL CEILING (no loop, no pantheon) ==="
GGML_VK_SPIN_WAIT=2000 LLAMA_GRAPH_CACHE=8 "$BIN/llama-pantheon-eval" \
  -m "$GGUF" -dev "$dev" -ngl 99 -c 8192 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 8 \
  --temp 0 --prompts "$P2" --out "$d/arm1_stock.jsonl"

echo "=== ARM 2: FULL-KIT BASELINE (LLAMA_LOOP_PROFILE=1, GGML_VK_SPIN_WAIT=2000) ==="
GGML_VK_SPIN_WAIT=2000 LLAMA_LOOP_PROFILE=1 "$BIN/llama-pantheon-eval" \
  -m "$GGUF" -dev "$dev" -ngl 99 -c 8192 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 8 \
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
  --pantheon "$PANT" --pantheon-effort medium --temp 0 \
  --prompts "$P2" --out "$d/arm2_fullkit.jsonl"

echo "=== ARM 3: FULL-KIT + TUNED R9700 VK ENV ==="
GGML_VK_SPIN_WAIT=2000 GGML_VK_FLOPS_PER_SUBMIT=100000000 GGML_VK_ALLOW_GRAPHICS_QUEUE=1 \
RADV_PERFTEST=transfer_queue GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 LLAMA_LOOP_PROFILE=1 \
"$BIN/llama-pantheon-eval" \
  -m "$GGUF" -dev "$dev" -ngl 99 -c 8192 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 -t 8 \
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
  --pantheon "$PANT" --pantheon-effort medium --temp 0 \
  --prompts "$P2" --out "$d/arm3_tuned_vk.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 30m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -aE 'ARM |\[pantheon-eval\] #|LLAMA_LOOP_PROFILE|LLAMA_PANTHEON_PROFILE' "$d/results.txt" | tr '\n' '; ' | cut -c1-1900)"
labjob_end
exit "$rc"
