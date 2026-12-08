# u/claude/p_pantheon9b_v21_harvest_code_aug: Augmented 12-domain router anchors (docstring completion, bare stubs, bug-fix, assert-TDD, concise math) + 24 artemis & 24 hephaestus code-struct traces (zero HumanEval, zero MBPP+)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "9B Pantheon v2.1 code-aug: router_anchors_aug + artemis(24) & hephaestus(24) docstring/bugfix traces (zero-HE/MBPP)" "/mnt/md0/models/qwen3.5-9b"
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
ROOT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1
AUG_FEAT="$ROOT/features_aug"
EXCL="$ROOT/exclude_ids.txt"
mkdir -p "$AUG_FEAT"

echo "$(date '+%F %T') === 1/3: Augmented 12-domain prefill-only router anchors (300/dom, incl. docstring/bugfix/assert/concise-math) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest-anchors \
  --model "$M" --adapter "$A" --pool "$ROOT/pantheon_router_pool_aug.jsonl" --exclude-ids "$EXCL" \
  --n-per-domain 300 --max-prompt-tokens 1024 \
  --out "$ROOT/router_anchors_aug.pt" --device cuda

echo "$(date '+%F %T') === 2/3: artemis code-aug (24 docstring-completion / bare-stub / assert-TDD, code-struct) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest \
  --model "$M" --adapter "$A" --pool "$ROOT/code_aug_pool.jsonl" --features-dir "$AUG_FEAT" \
  --domains artemis --exclude-ids "$EXCL" --code-struct --append \
  --n-deep 24 --min-cap 2048 --max-cap 4096 --pilot-n 6 --cap-mult 2.0 \
  --min-unit-tokens 16 --T 4 --halt-thr 0.98 --omega 0.15 --skip-thr 0.85 --skip-thr-think 0.995 \
  --device cuda

echo "$(date '+%F %T') === 3/3: hephaestus code-aug (24 docstring + buggy-function-fix, code-struct) ==="
bash ~/src/looper/bin/looper-env -m looper.pantheon9b harvest \
  --model "$M" --adapter "$A" --pool "$ROOT/code_aug_pool.jsonl" --features-dir "$AUG_FEAT" \
  --domains hephaestus --exclude-ids "$EXCL" --code-struct --append \
  --n-deep 24 --min-cap 2048 --max-cap 4096 --pilot-n 6 --cap-mult 2.0 \
  --min-unit-tokens 16 --T 4 --halt-thr 0.98 --omega 0.15 --skip-thr 0.85 --skip-thr-think 0.995 \
  --device cuda
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 30m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -a -E 'HARVEST_ANCHORS_DONE|HARVEST_DOM|HARVEST_SHARD_DONE' "$d/results.txt" | tail -8 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
