# u/claude/p_bf16_lcb_v6_32k_v22_b: Official BF16 LiveCodeBench v6 (Shard B, 87 @ 32K) with surgical Olympus v2.2 + 768 GDNHeadGates @ 0.45/0.50
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Official BF16 LiveCodeBench v6 Shard B (87 @ 32K, Olympus v2.2 + 768 gates 0.45/0.50)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-BF16.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
labjob_file pantheon_sidecar "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/bundle/qwen35-9b-pantheon-v2_2-gates-p45.gguf"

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
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/bundle/qwen35-9b-pantheon-v2_2-gates-p45.gguf"
PROMPT="/mnt/md0/evals/runs/q35_9b_official_bf16/prompts/lcb_v6_32k_shard_b.jsonl"
ODIR="/mnt/md0/evals/runs/q35_9b_official_bf16/out_bf16_gates_p45"
mkdir -p "$ODIR"

echo "$(date '+%F %T') === Official BF16 LiveCodeBench v6 Shard B (87 @ 32K, Olympus v2.2) ==="
"$BIN/llama-pantheon-eval" \
  -m "$GGUF" -dev "$dev" -ngl 99 -c 34816 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
  --pantheon "$PANT" --pantheon-effort medium --temp 0 \
  --pantheon-pre-thr 0.45 --pantheon-onset-thr 0.50 \
  --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
  --prompts "$PROMPT" \
  --out "$ODIR/bf16_v22_lcb_v6_32k_b.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 360m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -aE '===|\[pantheon-eval\] done|gdn_gates=' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
