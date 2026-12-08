# u/claude/p_pantheon9b_v21_harvest_a: 9B Pantheon v2.1 Harvest Shard A (12-domain router anchors + artemis code_algo n=64 code-struct + apollo math s0/2)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Pantheon v2.1 harvest A: 12-dom router anchors + artemis(64, code-struct) + apollo s0/2 (zero-MBPP)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "pantheon" "$HOME/src/pantheon"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export PYTHONPATH="$HOME/src/pantheon:$HOME/src/looper:${PYTHONPATH:-}"
M=/mnt/md0/models/qwen3.5-9b
A=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors
POOL=/mnt/md0/bicameral-data/dodekatheon_v1/pantheon_pool.jsonl
ROOT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1
FEAT="$ROOT/features"
EXCL="$ROOT/exclude_ids.txt"
mkdir -p "$FEAT"

if [ ! -f "$ROOT/router_anchors.pt" ]; then
  echo "$(date '+%F %T') === 1/3: 12-domain prefill-only router anchors (300/dom, zero-MBPP) ==="
  bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest-anchors \
    --model "$M" --adapter "$A" --pool "$POOL" --exclude-ids "$EXCL" \
    --n-per-domain 300 --max-prompt-tokens 1024 \
    --out "$ROOT/router_anchors.pt" --device cuda
fi

echo "$(date '+%F %T') === 2/3: artemis (code_algo, n=64, code-struct, sort-by-len, zero-MBPP) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest \
  --model "$M" --adapter "$A" --pool "$POOL" --features-dir "$FEAT" \
  --domains artemis --exclude-ids "$EXCL" --sort-by-len --code-struct --append \
  --n-deep 64 --min-cap 2048 --max-cap 4096 --pilot-n 8 --cap-mult 2.0 \
  --min-unit-tokens 16 --T 4 --halt-thr 0.98 --omega 0.15 --skip-thr 0.85 --skip-thr-think 0.995 \
  --device cuda

echo "$(date '+%F %T') === 3/3: apollo (math, s0/2 of 48 harder prompts, zero-MBPP) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest \
  --model "$M" --adapter "$A" --pool "$POOL" --features-dir "$FEAT" \
  --domains apollo --exclude-ids "$EXCL" --sort-by-len --append \
  --n-deep 48 --item-shard-idx 0 --item-num-shards 2 \
  --min-cap 2048 --max-cap 4096 --pilot-n 8 --cap-mult 2.0 \
  --min-unit-tokens 16 --T 4 --halt-thr 0.98 --omega 0.15 --skip-thr 0.85 --skip-thr-think 0.995 \
  --device cuda
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -a -E 'HARVEST_ANCHORS_DONE|HARVEST_DOM|HARVEST_SHARD_DONE' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
