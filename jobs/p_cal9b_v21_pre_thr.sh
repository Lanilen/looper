# u/claude/p_cal9b_v21_pre_thr: Calibrate 9B Pantheon v2.1 (pre_thr, onset_thr) on 14 cuts+misses+controls (16K, Q4_K_XL)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Pantheon v2.1 Threshold Calibration Sweep (14 items, 16K, Q4_K_XL)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "llama-loop-9b-v2-thr" "$HOME/src/llama-loop-9b-v2-thr"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
labjob_file pantheon_sidecar "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1.gguf"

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

GGUF="/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf"
PANT="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1.gguf"
PROMPTS="/mnt/md0/evals/runs/q35_9b_final_400_32k/cal_pre_thr/cal14_16k.jsonl"
ODIR="/mnt/md0/evals/runs/q35_9b_final_400_32k/cal_pre_thr/out"
mkdir -p "$ODIR"

for cfg in "cal_10_30 0.10 0.30" "cal_05_20 0.05 0.20" "cal_20_40 0.20 0.40"; do
  set -- $cfg
  tag=$1; pthr=$2; othr=$3
  echo "$(date '+%F %T') === 9B Cal $tag (pre_thr=$pthr onset_thr=$othr, 14 items, 16K) ==="
  "$BIN/llama-pantheon-eval" \
    -m "$GGUF" -dev "$dev" -ngl 99 -c 20480 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
    --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
    --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
    --pantheon "$PANT" --pantheon-effort medium --temp 0 \
    --pantheon-pre-thr "$pthr" --pantheon-onset-thr "$othr" \
    --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
    --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
    --prompts "$PROMPTS" \
    --out "$ODIR/${tag}.jsonl"
done
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 90m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp -f /mnt/md0/evals/runs/q35_9b_final_400_32k/cal_pre_thr/out/cal_*.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -aE '===|\[pantheon-eval\] done' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
