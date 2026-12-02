# u/claude/p_eval9b_stock_b: Stock Qwen3.5-9B-UD-Q4_K_XL baseline (part B: AIME 2024 x4, MMLU-Pro 500, quarantined GPQA Diamond 198)
# GPQA outputs stay strictly in /mnt/md0/evals-quarantine/runs/q35q4/ (mode 600, opaque IDs + aggregate score only).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "stock Qwen3.5-9B baseline B (AIME 2024, MMLU-Pro 500, quarantined GPQA Diamond)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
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
Q=/mnt/md0/evals-quarantine/runs/q35q4
mkdir -p "$R"
mkdir -p -m 700 "$Q"
PORT=8094
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') eval9b stock B on $CARD_0 = $dev (port $PORT)"
# -c 278528 -np 8 = 34816 tok/slot (matches existing aime25 & lcb baseline config)
$L/build-vk/bin/llama-server \
  -m /mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf \
  -dev "$dev" -ngl 99 -c 278528 -np 8 -fa on -b 2048 -ub 512 \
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

echo "=== mmlu_pro (500 slice, think, max=8192) ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" run \
  --set mmlu_pro --mode think --mmlu-slice 500 --backend server --port "$PORT" \
  --model /mnt/md0/models/qwen3.5-9b --out "$R/mmlu_pro500_think.jsonl" \
  --samples 1 --par 8 --max-tokens 8192 --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8

echo "=== gpqa (QUARANTINED 198, think, max=16384) ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" run \
  --set gpqa --mode think --backend server --port "$PORT" \
  --model /mnt/md0/models/qwen3.5-9b --out "$Q/gpqa_think.jsonl" \
  --samples 1 --par 8 --max-tokens 16384 --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8

echo "=== aime24 (30 x 4, think, max=32768) ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" run \
  --set aime24 --mode think --backend server --port "$PORT" \
  --model /mnt/md0/models/qwen3.5-9b --out "$R/aime24_think.jsonl" \
  --samples 4 --par 8 --max-tokens 32768 --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8

echo "=== SUMMARY B ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" summary \
  "$R/mmlu_pro500_think.graded.jsonl" "$Q/gpqa_think.graded.jsonl" "$R/aime24_think.graded.jsonl"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35q4/mmlu_pro500_think.graded.jsonl /mnt/md0/evals/runs/q35q4/aime24_think.graded.jsonl "$d/" 2>/dev/null || true
# NOTE: never copy gpqa_think.graded.jsonl outside /mnt/md0/evals-quarantine; only aggregate summary line goes to labjob_note
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
