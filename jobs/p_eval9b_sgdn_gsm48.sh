# u/claude/p_eval9b_sgdn_gsm48: Live verification of Stage-1 Single-GDN (stage1_shared_gdn/adapter-600.safetensors)
# on GSM8K-48 greedy Think: Quality Mode (halt098+o015), Fast Mode (skip70/t95+halt098+o015),
# PLUS true B=1 single-stream 12-item wall-clock & closure parity check (SkipGate OFF vs ON).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "HF BF16 think GSM8K-48 + true B=1 parity: stage1_shared_gdn (Quality + SkipGate)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/stage1_shared_gdn/adapter-600.safetensors
R=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
mkdir -p "$R"

echo "$(date '+%F %T') === gsm8k/think-48 | sgdn_h98_o015 (B=8) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$R/gsm48_sgdn_h98_o015.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === gsm8k/think-48 | sgdn_skip70_t95_h98_o015 (B=8) ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$R/gsm48_sgdn_skip70_t95_h98_o015.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.70 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15

echo "$(date '+%F %T') === TRUE B=1 CHECK: gsm8k/think-12 | sgdn_b1_skip_off ==="
t0=$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$R/gsm12_sgdn_b1_skip_off.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL skip_off=$(( $(date +%s) - t0 ))s"

echo "$(date '+%F %T') === TRUE B=1 CHECK: gsm8k/think-12 | sgdn_b1_skip70_t95 ==="
t0=$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "$M" \
  --out "$R/gsm12_sgdn_b1_skip70_t95.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "$A" --hf-mode loop --T 4 --skip-thr 0.70 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL skip70_t95=$(( $(date +%s) - t0 ))s"

echo "=== GSM8K SHARED_GDN SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "$R/gsm48_stock_T1.graded.jsonl" \
  "$R/gsm48_loop_T4_halt098_o015.graded.jsonl" \
  "$R/gsm48_sgdn_h98_o015.graded.jsonl" \
  "$R/gsm48_sgdn_skip70_t95_h98_o015.graded.jsonl" \
  "$R/gsm12_sgdn_b1_skip_off.graded.jsonl" \
  "$R/gsm12_sgdn_b1_skip70_t95.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm*_sgdn_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'graded\.jsonl:|TRUE_B1_WALL' "$d/results.txt" | tail -10 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
