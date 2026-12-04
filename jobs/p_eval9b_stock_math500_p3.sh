# u/claude/p_eval9b_stock_math500_p3: Finish stock Qwen3.5-9B-UD-Q4_K_XL MATH-500 Think (385->500/500 + grade, ~65 min)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "Stock Qwen3.5-9B UD-Q4_K_XL baseline: MATH-500 Think finish p3 (385->500/500)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
d=$(labjob_dir)
L=$HOME/src/llama.cpp
labjob_code "llama.cpp" "$L"
labjob_code "looper" "$HOME/src/looper"
labjob_file model "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"

cat > "$d/run.sh" << 'EOS'
set -uo pipefail
d=$1
L=$HOME/src/llama.cpp
PY=$HOME/venvs/loop/bin/python
R=/mnt/md0/evals/runs/q35q4
mkdir -p "$R"
PORT=8096
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') eval9b stock MATH-500 (p3 -> 500) on $CARD_0 = $dev (port $PORT)"

$L/build-vk/bin/llama-server \
  -m /mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf \
  -dev "$dev" -ngl 99 -c 131072 -np 8 -fa on -b 2048 -ub 512 \
  --port "$PORT" --no-webui > "$d/server.log" 2>&1 &
sp=$!
trap 'kill -INT $sp 2>/dev/null; wait $sp 2>/dev/null' EXIT

for i in $(seq 1 300); do
  curl -s "http://127.0.0.1:$PORT/health" | grep -q ok && break
  kill -0 "$sp" 2>/dev/null || { echo "server gone"; tail -20 "$d/server.log"; exit 1; }
  sleep 2
done
echo "$(date '+%F %T') server up"

E=$HOME/src/looper/eval/eval9b.py
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" run \
  --set math500 --mode think --backend server --port "$PORT" \
  --model /mnt/md0/models/qwen3.5-9b --out "$R/math500_think.jsonl" \
  --samples 1 --par 8 --max-tokens 16384 --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8

echo "=== MATH-500 STOCK SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" summary "$R/math500_think.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35q4/math500_think.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tail -4 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
