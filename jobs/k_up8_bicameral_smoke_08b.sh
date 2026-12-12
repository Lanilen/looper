# u/claude/k_up8_bicameral_smoke_08b: 3-prompt Vulkan bit-exact parity smoke test comparing up8/bicameral-test vs loop-pantheon-preview on Qwen3.5-0.8B-BF16
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "up8/bicameral-test vs loop-pantheon-preview 0.8B Vulkan parity smoke test" "/mnt/md0/bicameral-runs/Qwen3.5-0.8B-BF16.gguf"
d=$(labjob_dir)
labjob_code "llama-up8-bicameral" "$HOME/src/llama-up8-bicameral"
labjob_code "llama-loop-pantheon-preview" "$HOME/src/llama-loop-pantheon-preview"
labjob_file loop_sidecar "/mnt/md0/looper-runs/qwen35-08b/rlvr_drgrpo_shared_gdn/qwen35-0.8b-loop-shared-gdn.gguf"
labjob_file pantheon_sidecar "/mnt/md0/bicameral-runs/dodekatheon_v1/qwen35-0.8b-pantheon-v2_1.gguf"

cat > "$d/prompts.jsonl" << 'JSONL'
{"id":"smoke_math","suite":"math","idx":0,"prompt":"<|im_start|>user\nA store sells apples for $2 each and oranges for $3 each. If Maria buys 5 apples and 4 oranges, how much does she spend in total? Put your final answer inside \\boxed{...}.<|im_end|>\n<|im_start|>assistant\n<think>\n","thinking":true,"max_new":1024,"temp":0.0,"top_p":0.95,"top_k":20,"presence_penalty":0.0,"seed":0}
{"id":"smoke_code","suite":"code","idx":1,"prompt":"<|im_start|>system\nYou are an expert Python programmer. Write clean, correct, self-contained Python code.<|im_end|>\n<|im_start|>user\nWrite a Python function `is_palindrome(s: str) -> bool` that returns True if `s` reads the same forwards and backwards (case-insensitive, ignoring non-alphanumeric characters).<|im_end|>\n<|im_start|>assistant\n<think>\n","thinking":true,"max_new":1024,"temp":0.0,"top_p":0.95,"top_k":20,"presence_penalty":0.0,"seed":0}
{"id":"smoke_logic","suite":"logic","idx":2,"prompt":"<|im_start|>user\nAlice, Bob, and Carol are standing in a line. Alice is behind Bob. Carol is in front of Bob. Who is first in line?<|im_end|>\n<|im_start|>assistant\n<think>\n","thinking":true,"max_new":1024,"temp":0.0,"top_p":0.95,"top_k":20,"presence_penalty":0.0,"seed":0}
JSONL

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
dev=$(~/localcoder/cards.py --env | sed -n "s/^${CARD_0^^}=//p")
[ -n "$dev" ] || { echo "no Vulkan device for $CARD_0"; exit 1; }
echo "$(date '+%F %T') card=$CARD_0 (${CARD_PCI_0:-?}) dev=$dev"

GGUF="/mnt/md0/bicameral-runs/Qwen3.5-0.8B-BF16.gguf"
LOOP="/mnt/md0/looper-runs/qwen35-08b/rlvr_drgrpo_shared_gdn/qwen35-0.8b-loop-shared-gdn.gguf"
PANT="/mnt/md0/bicameral-runs/dodekatheon_v1/qwen35-0.8b-pantheon-v2_1.gguf"

COMMON=(
  -m "$GGUF" -dev "$dev" -ngl 99 -c 4096 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4
  --loop-adapter "$LOOP" --loop-passes 4 --loop-halt-thr 0.92 --loop-omega 0.0
  --loop-skip-thr-think 0.95 --loop-skip-thr-answer 0.95
  --pantheon "$PANT" --pantheon-effort medium --temp 0
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0
  --prompts "$d/prompts.jsonl"
)

echo "=== [1/2] Baseline: loop-pantheon-preview ==="
BIN_OLD="$HOME/src/llama-loop-pantheon-preview/build-vk/bin"
LD_LIBRARY_PATH="$BIN_OLD:${LD_LIBRARY_PATH:-}" "$BIN_OLD/llama-pantheon-eval" "${COMMON[@]}" --out "$d/out_old.jsonl"

echo "=== [2/2] Merged: up8/bicameral-test ==="
BIN_NEW="$HOME/src/llama-up8-bicameral/build-vk/bin"
LD_LIBRARY_PATH="$BIN_NEW:${LD_LIBRARY_PATH:-}" "$BIN_NEW/llama-pantheon-eval" "${COMMON[@]}" --out "$d/out_new.jsonl"

python3 - "$d/out_old.jsonl" "$d/out_new.jsonl" << 'PY'
import json, pathlib, sys
old = {json.loads(l)["id"]: json.loads(l) for l in pathlib.Path(sys.argv[1]).read_text().splitlines() if l.strip()}
new = {json.loads(l)["id"]: json.loads(l) for l in pathlib.Path(sys.argv[2]).read_text().splitlines() if l.strip()}
assert set(old) == set(new) and len(old) == 3, f"ID mismatch: {set(old)} vs {set(new)}"
exact = 0
for cid in ["smoke_math", "smoke_code", "smoke_logic"]:
    a, b = old[cid], new[cid]
    same_txt = (a["text"] == b["text"])
    if same_txt:
        exact += 1
    print(
        f"PARITY[{cid:11s}]: exact_text={same_txt} | "
        f"tok={a['n_tokens']}->{b['n_tokens']} | dom={a['top_domain']}->{b['top_domain']} | "
        f"rw={a['n_rewinds']}->{b['n_rewinds']} | delphi={a.get('closed_by_delphi')}->{b.get('closed_by_delphi')} | "
        f"avgP={a['avg_passes']:.2f}->{b['avg_passes']:.2f} | "
        f"spd={a['tok_per_s']:.1f}->{b['tok_per_s']:.1f} tok/s",
        flush=True,
    )
    assert b["closed_think"], f"{cid} did not close think!"
    assert a["top_domain"] == b["top_domain"], f"{cid} domain mismatch!"
print(f"SMOKE_PARITY_SUMMARY: exact_text={exact}/3 ALL_CLOSED=True", flush=True)
PY
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop-dev --max-wait 15m -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -aE 'PARITY\[|SMOKE_PARITY_SUMMARY' "$d/results.txt" | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
