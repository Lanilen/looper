# u/claude/p_distill_9b_s1: On-policy self-distillation of Qwen3.5-9B verified traces (shard 1/2)
# on the second R9700 via llama-server (-np 16, -c 73728 = 4608 tok/slot, temp 0.6 / top-p 0.95 / top-k 20).
# Resumable output under /mnt/md0/looper-train/traces9b.shard1.jsonl.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "distill Qwen3.5-9B verified traces shard 1/2" "/mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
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
PORT=8092
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') shard 1/2 on card $CARD_0 = $dev (port $PORT)"
$L/build-vk/bin/llama-server \
  -m /mnt/md0/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf \
  -dev "$dev" -ngl 99 -c 73728 -np 16 -fa on -b 2048 -ub 512 \
  --port "$PORT" --no-webui > "$d/server.log" 2>&1 &
sp=$!
trap 'kill -INT $sp 2>/dev/null; wait $sp 2>/dev/null' EXIT
for i in $(seq 1 300); do
  curl -s "http://127.0.0.1:$PORT/health" | grep -q ok && break
  kill -0 "$sp" 2>/dev/null || { echo "server gone"; tail -20 "$d/server.log"; exit 1; }
  sleep 2
done
echo "$(date '+%F %T') server up"
cd ~/src/looper
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$PY" -m looper.distill9b \
  --pool /mnt/md0/looper-train/pool9b.jsonl \
  --model /mnt/md0/models/qwen3.5-9b \
  --port "$PORT" \
  --out /mnt/md0/looper-train/traces9b.shard1.jsonl \
  --state /mnt/md0/looper-train/traces9b.shard1.state.jsonl \
  --shard 1/2 --par 16 --grade-jobs 6 \
  --max-tokens 4096 --max-direct-tokens 1024 --max-total-len 4096 \
  --direct-frac 0.10 --temp 0.6 --top-p 0.95 --top-k 20 --seed 200
rc=$?
echo "$(date '+%F %T') distill9b shard 1/2 exit $rc"
exit "$rc"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
n_ok=$(wc -l < /mnt/md0/looper-train/traces9b.shard1.jsonl 2>/dev/null || echo 0)
n_st=$(wc -l < /mnt/md0/looper-train/traces9b.shard1.state.jsonl 2>/dev/null || echo 0)
labjob_note summary "exit=$rc kept=$n_ok checked=$n_st; $(tail -3 "$d/results.txt" | tr '\n' ' ' | cut -c1-400)"
labjob_end
exit "$rc"
