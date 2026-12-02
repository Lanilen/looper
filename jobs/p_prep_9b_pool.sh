# u/claude/p_prep_9b_pool: Build strictly benchmark-disjoint, machine-verifiable 6,000-prompt
# pool for Qwen3.5-9B self-distillation on perseus (CPU-only).
# Indexes all 10 eval benchmarks + BBH including quarantined GPQA Diamond (in-memory hash only;
# zero GPQA text printed or logged).
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "build deduped 9B training prompt pool and contamination audit"
d=$(labjob_dir)
OUT=/mnt/md0/looper-train/pool9b.jsonl
cd ~/src/looper
~/venvs/loop/bin/python -m looper.prep9b --out "$OUT" --seed 42 2>&1 | tee "$d/prep9b.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -eq 0 ] && [ -f "$OUT.audit.json" ]; then
  cp "$OUT.audit.json" "$d/pool9b.audit.json"
  summary=$(~/venvs/loop/bin/python -c "import json; a=json.load(open('$OUT.audit.json')); print(f\"total={a['total_prompts']} overlaps={a['surviving_eval_overlaps']} gpqa_idx={a['gpqa_quarantine_indexed']} domains={a['domains']}\")")
  labjob_note summary "$summary"
fi
labjob_end
exit "$rc"
