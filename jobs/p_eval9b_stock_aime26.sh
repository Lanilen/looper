# u/claude/p_eval9b_stock_aime26: Stock Qwen3.5-9B-UD-Q4_K_XL baseline on MathArena/aime_2026 (30 x 4, 32K cap)
# Matches AIME 2025 baseline protocol (llama-server -np 8, temp=0.6/top-p=0.95/top-k=20) on a single R9700.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "Stock Qwen3.5-9B UD-Q4_K_XL baseline: AIME 2026 x4 (32K cap)" "/mnt/md0/models/qwen3.5-9b-gguf/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
eval "$(python3 ~/traces/cards.py --env)"
DEV_NAME="${CARD_0_NAME:-r9700b}"
VK_DEV="$(python3 ~/traces/cards.py --vk "$DEV_NAME")"
GGUF=/mnt/md0/models/qwen3.5-9b-gguf/Qwen3.5-9B-UD-Q4_K_XL.gguf
HF=/mnt/md0/models/qwen3.5-9b
R=/mnt/md0/evals/runs/q35q4
mkdir -p "$R"
PORT=8096

~/src/llama.cpp/build-vk/bin/llama-server \
  -m "$GGUF" -dev "$VK_DEV" -ngl 99 -np 8 -c 262144 -b 2048 -ub 2048 -fa on \
  --port "$PORT" > "$d/server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT

for i in $(seq 1 90); do
  curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break
  sleep 2
done
echo "$(date '+%F %T') server up on $VK_DEV (port $PORT)"

HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py run \
  --set aime26 --mode think --backend server --port "$PORT" --model "$HF" \
  --out "$R/aime26_think.jsonl" --samples 4 --par 8 --max-tokens 32768 \
  --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8

echo "=== AIME 2026 STOCK SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary "$R/aime26_think.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35q4/aime26_think.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -4 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
