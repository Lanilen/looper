# u/claude/p_eval9b_sgdn_v2_skip: 4-domain Calibrated SkipGate + true B=1 verification of Stage-1 Single-GDN v2
# (stage1_shared_gdn_v2/adapter-600.safetensors): skip85/t95+halt098+o015 across GSM8K-48, HumanEvalFix-32,
# MATH-32, MMLU-Pro-32, PLUS true B=1 12-item GSM8K wall-clock & parity check (SkipGate OFF vs ON).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 4-domain SkipGate + true B=1 verify: stage1_shared_gdn_v2 (skip85/t95)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn_v2/adapter-600.safetensors
RG=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
RM=/mnt/md0/evals/runs/q35_9b_hf_think_math32
RML=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
RH=/mnt/md0/evals/runs/q35_9b_hf_think_hefix32
mkdir -p "$RG" "$RM" "$RML" "$RH"

echo "$(date '+%F %T') === gsm8k/think-48 | sgdn_v2_skip85_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm48_sgdn_v2_skip85_t95_h98_o015.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === humanevalfix/think-32 | sgdn_v2_skip85_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set humanevalfix --mode think --backend hf --model "$M" \
  --out "$RH/hefix32_sgdn_v2_skip85_t95_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 3072 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === math500/think-32 | sgdn_v2_skip85_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set math500 --mode think --backend hf --model "$M" \
  --out "$RM/math32_sgdn_v2_skip85_t95_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === mmlu_pro/think-32 | sgdn_v2_skip85_t95_h98_o015 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "$M" \
  --out "$RML/mmlu32_sgdn_v2_skip85_t95_h98_o015.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === TRUE B=1 CHECK: gsm8k/think-12 | sgdn_v2_b1_skip_off ==="
t0=$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm12_sgdn_v2_b1_skip_off.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL v2_skip_off=$(( $(date +%s) - t0 ))s"

echo "$(date '+%F %T') === TRUE B=1 CHECK: gsm8k/think-12 | sgdn_v2_b1_skip85_t95 ==="
t0=$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$RG/gsm12_sgdn_v2_b1_skip85_t95.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL v2_skip85_t95=$(( $(date +%s) - t0 ))s"

echo "=== 4-DOMAIN SKIPGATE + B=1 SUMMARY (sgdn-v2) ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$RG/gsm48_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RM/math32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RML/mmlu32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RH/hefix32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "$RG/gsm12_sgdn_v2_b1_skip_off.graded.jsonl" \
  "$RG/gsm12_sgdn_v2_b1_skip85_t95.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm*_sgdn_v2_skip*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm12_sgdn_v2_b1_*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_math32/math32_sgdn_v2_skip*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_mmlu32/mmlu32_sgdn_v2_skip*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_hefix32/hefix32_sgdn_v2_skip*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'sgdn_v2_.*graded\.jsonl:|TRUE_B1_WALL' "$d/results.txt" | tail -10 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
