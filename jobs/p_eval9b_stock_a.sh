# u/claude/p_eval9b_stock_a: Stock Qwen3.5-9B-UD-Q4_K_XL baseline (part A: Coding Direct+Think + MATH-500)
# Resumable outputs under /mnt/md0/evals/runs/q35q4/ (reuses existing aime25=60.8% and lcb=52.6%).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "stock Qwen3.5-9B baseline A (HumanEval+, MBPP+, HumanEvalFix, MATH-500)" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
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
PORT=8093
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') eval9b stock A on $CARD_0 = $dev (port $PORT)"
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
run_one() {
  local set_="$1" mode="$2" maxt="$3" out="$4"
  echo "=== $set_ ($mode, max=$maxt) ==="
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" run \
    --set "$set_" --mode "$mode" --backend server --port "$PORT" \
    --model /mnt/md0/models/qwen3.5-9b --out "$out" \
    --samples 1 --par 8 --max-tokens "$maxt" --temp 0.6 --top-p 0.95 --top-k 20 --jobs 8
}
# Direct-mode coding (temp 0.0 / greedy-like or 0.6 — match 27B temp 0.6, top-p 0.95)
run_one humanevalp   direct  2048 "$R/humanevalp_direct.jsonl"
run_one mbppp        direct  2048 "$R/mbppp_direct.jsonl"
run_one humanevalfix direct  2048 "$R/humanevalfix_direct.jsonl"
# Think-mode coding + MATH-500
run_one humanevalp   think   8192 "$R/humanevalp_think.jsonl"
run_one mbppp        think   8192 "$R/mbppp_think.jsonl"
run_one humanevalfix think   8192 "$R/humanevalfix_think.jsonl"
run_one math500      think  16384 "$R/math500_think.jsonl"
echo "=== SUMMARY A ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" "$E" summary \
  "$R"/humanevalp_direct.graded.jsonl "$R"/mbppp_direct.graded.jsonl "$R"/humanevalfix_direct.graded.jsonl \
  "$R"/humanevalp_think.graded.jsonl "$R"/mbppp_think.graded.jsonl "$R"/humanevalfix_think.graded.jsonl \
  "$R"/math500_think.graded.jsonl
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35q4/*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a 'graded\.jsonl:' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
