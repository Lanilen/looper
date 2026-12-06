# u/claude/p_pantheon9b_harvest_s0: Shard 0/2 (6 domains: apollo, hephaestus, demeter, hermes, dionysus, hera)
# of 9B Pantheon v2 internal-state trace harvesting on post-Dr.GRPO + SkipGate champion.
# Runs in parallel with Shard 1/2 across perseus R9700 + R9700b (resumable per domain, SIGTERM-safe).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Pantheon v2 harvest shard 0/2 (6 domains, shared_gdn + adaptive cap)" "/mnt/md0/models/qwen3.5-9b"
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
FEAT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/features
mkdir -p "$FEAT"

bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest \
  --model "$M" --adapter "$A" --pool "$POOL" --features-dir "$FEAT" \
  --shard-idx 0 --num-shards 2 \
  --n-deep 24 --n-fast 16 --min-cap 1024 --max-cap 4096 --pilot-n 6 --cap-mult 2.0 \
  --min-unit-tokens 16 --T 4 --halt-thr 0.98 --omega 0.15 --skip-thr 0.85 --skip-thr-think 0.99 \
  --device cuda
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -a -E 'HARVEST_DOM|HARVEST_SHARD_DONE' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
