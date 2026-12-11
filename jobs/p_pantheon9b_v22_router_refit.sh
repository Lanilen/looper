# u/claude/p_pantheon9b_v22_router_refit: Surgical Olympus v2.2 router-only refit (90 TACO + balanced system headers, specialists/Delphi/768 gates frozen) + 9-suite routing audit + GGUF patch
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Surgical Olympus v2.2 router-only refit + 9-suite routing audit + GGUF patch" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "pantheon" "$HOME/src/pantheon"
labjob_code "llama-loop-9b-v2" "$HOME/src/llama-loop-9b-v2"
labjob_file v21_gguf "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1-gates-p45.gguf"
labjob_file router_pool "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/router_pool_9b_v2_2.jsonl"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
cd ~/src/looper
export PYTHONPATH="$HOME/src/pantheon:$HOME/src/looper:${PYTHONPATH:-}"

echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?})"
bash ~/src/looper/bin/looper-env ~/src/looper/scripts/refit_router_v22_9b.py \
  --pool /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/router_pool_9b_v2_2.jsonl \
  --eval-root /mnt/md0/evals/runs/q35_9b_official_bf16 \
  --v21-bundle /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle \
  --v21-gguf /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1-gates-p45.gguf \
  --work-dir /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2 \
  --device cuda

echo "$(date '+%F %T') === Verify test-pantheon on qwen35-9b-pantheon-v2_2-gates-p45.gguf ==="
BIN="$HOME/src/llama-loop-9b-v2/build-vk/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
"$BIN/test-pantheon" "/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/bundle/qwen35-9b-pantheon-v2_2-gates-p45.gguf"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 60m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp -f /mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2/router_v22_summary.json "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'ROUTER_REFIT|ROUTE_DIAG|GGUF_PATCH|OLYMPUS_V22|ALL PASSED' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
