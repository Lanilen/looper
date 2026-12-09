# u/claude/p_bench9b_v21_bf16_hard44: Download Qwen3.5-9B-BF16.gguf and benchmark 44 hard+failed Final-400 items (BF16 vs Q4_K_XL parity check)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Full-Kit v2.1 BF16 vs Q4_K_XL Hard-44 Parity Check (llama-loop-9b-v2)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-BF16.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
labjob_file pantheon_sidecar "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1.gguf"

# Step 1: Download BF16 GGUF outside any GPU grant (never hold a GPU lease during network I/O)
GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-BF16.gguf"
if [ ! -s "$GGUF" ]; then
  echo "$(date '+%F %T') Downloading unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-BF16.gguf ..." > "$d/download.log"
  "$HOME/venvs/loop/bin/hf" download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-BF16.gguf \
    --local-dir /mnt/md0/models/Qwen3.5-9B-GGUF >> "$d/download.log" 2>&1
  dl_rc=$?
  if [ "$dl_rc" -ne 0 ] || [ ! -s "$GGUF" ]; then
    labjob_note summary "download failed rc=$dl_rc"
    labjob_end
    exit 1
  fi
  echo "$(date '+%F %T') Download complete: $(ls -lh "$GGUF")" >> "$d/download.log"
fi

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

BIN="$HOME/src/llama-loop-9b-v2/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-BF16.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1.gguf"
PDIR="/mnt/md0/evals/runs/q35_9b_final_400_32k/bf16_hard44/prompts"
ODIR="/mnt/md0/evals/runs/q35_9b_final_400_32k/bf16_hard44/out"
mkdir -p "$ODIR"

for suite in bbh mbpp gsm8k math500; do
  n=$(wc -l < "$PDIR/hard44_${suite}_32k.jsonl")
  echo "$(date '+%F %T') === 9B Full-Kit v2.1 BF16 32K Hard-44: $suite ($n items) ==="
  "$BIN/llama-pantheon-eval" \
    -m "$GGUF" -dev "$dev" -ngl 99 -c 34816 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
    --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
    --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
    --pantheon "$PANT" --pantheon-effort medium --temp 0 \
    --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
    --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
    --prompts "$PDIR/hard44_${suite}_32k.jsonl" \
    --out "$ODIR/bf16_v21_${suite}_32k.jsonl"
done
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 30m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp -f /mnt/md0/evals/runs/q35_9b_final_400_32k/bf16_hard44/out/bf16_v21_*_32k.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -aE '===|\[pantheon-eval\] done' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
