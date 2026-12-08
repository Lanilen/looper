# u/claude/p_bench9b_base_400_math_gsm: Pure Baseline Qwen3.5-9B Q4_K_XL (HF recommended thinking settings, 32K) on reserved MATH-500 (100) + GSM8K (100)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Baseline 32K Final-400 (MATH-500 100 + GSM8K 100, HF recommended thinking, llama-loop-9b-v2)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
export VK_DRIVER_FILES="$HOME/mesa/26.2/share/vulkan/icd.d/radeon_icd.x86_64.json"
export GGML_VK_SPIN_WAIT=2000
export GGML_VK_FLOPS_PER_SUBMIT=100000000
export GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
export LLAMA_GRAPH_CACHE=8
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?}) dev=$dev"

BIN="$HOME/src/llama-loop-9b-v2/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
PDIR="/mnt/md0/evals/runs/q35_9b_final_400_32k/prompts"
ODIR="/mnt/md0/evals/runs/q35_9b_final_400_32k/out"
mkdir -p "$ODIR"

for suite in math500 gsm8k; do
  echo "$(date '+%F %T') === 9B Baseline 32K (HF recommended thinking): $suite (100 items) ==="
  "$BIN/llama-pantheon-eval" \
    -m "$GGUF" -dev "$dev" -ngl 99 -c 34816 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
    --pantheon-effort off \
    --prompts "$PDIR/base_${suite}_32k.jsonl" \
    --out "$ODIR/base_${suite}_32k.jsonl"
done
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 30m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp -f /mnt/md0/evals/runs/q35_9b_final_400_32k/out/base_math500_32k.jsonl /mnt/md0/evals/runs/q35_9b_final_400_32k/out/base_gsm8k_32k.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -aE '===|\[pantheon-eval\] done' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
