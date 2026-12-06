# u/claude/p_eval9b_rlvr_v2_skip: 4-domain Calibrated SkipGate (skip85/t99) + LongBench-v2 Direct-32
# + true B=1 wall-clock check on post-Dr.GRPO v2 9B champion (`rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors`).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 4-domain + LongBench-v2 + B=1 SkipGate verify: post-Dr.GRPO v2 (skip85/t99)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors
RG=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
RM=/mnt/md0/evals/runs/q35_9b_hf_think_math32
RML=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
RH=/mnt/md0/evals/runs/q35_9b_hf_think_hefix32
RLB=/mnt/md0/evals/runs/q35_9b_hf_direct_lbv2_s32
mkdir -p "$RG" "$RM" "$RML" "$RH" "$RLB"

echo "$(date '+%F %T') === gsm8k/think-48 | rlvr_v2_skip85_t99 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm48_rlvr_v2_skip85_t99.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === humanevalfix/think-32 | rlvr_v2_skip85_t99 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$RH/hefix32_rlvr_v2_skip85_t99.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === math500/think-32 | rlvr_v2_skip85_t99 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set math500 --mode think --backend hf --model "$M" \
  --out "$RM/math32_rlvr_v2_skip85_t99.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === mmlu_pro/think-32 | rlvr_v2_skip85_t99 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$RML/mmlu32_rlvr_v2_skip85_t99.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === longbench_v2/direct-32 | rlvr_v2_skip99 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set longbench_v2 --lb-length short --lb-max-ctx-chars 64000 \
  --mode direct --backend hf --model "$M" \
  --out "$RLB/lbv2_d32_rlvr_v2_skip99.jsonl" \
  --limit 32 --samples 1 --par 1 --max-tokens 512 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.99 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === TRUE B=1 CHECK: gsm8k/think-12 | rlvr_v2_b1_skip85_t99 ==="
t0=$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm12_rlvr_v2_b1_skip85_t99.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.99 --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL rlvr_v2_skip85_t99=$(( $(date +%s) - t0 ))s"

echo "=== POST-DRGRPO SKIPGATE SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$RG/gsm48_rlvr_v2_skip85_t99.graded.jsonl" \
  "$RM/math32_rlvr_v2_skip85_t99.graded.jsonl" \
  "$RML/mmlu32_rlvr_v2_skip85_t99.graded.jsonl" \
  "$RH/hefix32_rlvr_v2_skip85_t99.graded.jsonl" \
  "$RLB/lbv2_d32_rlvr_v2_skip99.graded.jsonl" \
  "$RG/gsm12_rlvr_v2_b1_skip85_t99.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_*/*_rlvr_v2_*skip*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'rlvr_v2_.*skip.*graded\.jsonl:|TRUE_B1_WALL' "$d/results.txt" | tail -10 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
