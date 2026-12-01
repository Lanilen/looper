#!/bin/bash
# mkeval.sh LABEL GGUF PORT [SMOKE]: writes p_l9_eval_LABEL.sh, the baseline eval of one GGUF on one R9700 (loop9b grant):
# AIME 2025 x4 samples and LiveCodeBench v6 x1 at 32768 tokens, temp 0.6 / top-p 0.95 / top-k 20, llama-server -np 8.
# SMOKE=1: 2 AIME + 4 LCB problems at 12000 tokens, to check the pipeline.
set -euo pipefail
label=$1 gguf=$2 port=$3 smoke=${4:-0}
here=$(dirname "$(readlink -f "$0")")
b64=$(base64 -w0 "$here/../eval/evalrun.py")
if [ "$smoke" = 1 ]; then AIME="--samples 1 --limit 2 --max-tokens 12000"; LCB="--samples 1 --limit 4 --max-tokens 12000"
else AIME="--samples 4 --max-tokens 32768"; LCB="--samples 1 --max-tokens 32768"; fi
cat > "$here/p_l9_eval_$label.sh" << EOF2
# u/claude/p_l9_eval_$label: the looped 9B's baseline (the user 12-01: "Yes, start baseline"): $gguf on one R9700
# (loop9b grant), llama-server -np 8 -c 8 x 34816, temp 0.6 / top-p 0.95 / top-k 20 (the distill card's = Qwen3.5's).
#   AIME 2025 (MathArena/aime_2025): $AIME
#   LiveCodeBench v6 (code_generation_lite test6.jsonl, 175 problems): $LCB
# evalrun.py (~/src/looper/eval) is carried in this script. Answers go to /mnt/md0/evals/runs/$label (not the
# job's own dir), so a stopped or resubmitted run resumes from them; the job dir keeps the logs.
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "$label" "$gguf"
d=\$(labjob_dir)
L=\$HOME/src/llama.cpp
labjob_code "llama.cpp" "\$L"
labjob_file model "$gguf"
echo "$b64" | base64 -d > \$d/evalrun.py
cat > \$d/run.sh << 'EOS'
set -uo pipefail
d=\$1; R=/mnt/md0/evals/runs/$label; mkdir -p \$R; L=\$HOME/src/llama.cpp; PY=\$HOME/venvs/pen/bin/python; E=/mnt/md0/evals; PORT=$port
dev=\$(~/localcoder/cards.py --env | sed -n "s/^\${CARD_0^^}=//p")
[ -n "\$dev" ] || { echo "no Vulkan device for \$CARD_0"; exit 1; }
echo "\$(date '+%F %T') card \$CARD_0 = \$dev"
\$L/build-vk/bin/llama-server -m $gguf -dev \$dev -ngl 99 -c 278528 -np 8 -fa on --jinja -b 2048 -ub 512 --port \$PORT --no-webui > \$d/server.log 2>&1 &
sp=\$!
for i in \$(seq 1 300); do curl -s 127.0.0.1:\$PORT/health | grep -q ok && break; kill -0 \$sp 2>/dev/null || { echo "server gone"; tail -5 \$d/server.log; exit 1; }; sleep 2; done
echo "\$(date '+%F %T') server up"
\$PY \$d/evalrun.py gen --port \$PORT --set aime --data \$E/aime_2025/data/train-00000-of-00001.parquet --out \$R/aime.jsonl $AIME > \$d/gen-aime.log 2>&1
echo "\$(date '+%F %T') aime gen exit \$?"
\$PY \$d/evalrun.py gen --port \$PORT --set lcb --data \$E/lcb/test6.jsonl --out \$R/lcb.jsonl $LCB > \$d/gen-lcb.log 2>&1
echo "\$(date '+%F %T') lcb gen exit \$?"
grep -a "^print_info: model\|n_ctx_seq\|graph splits" \$d/server.log | head -5
kill -INT \$sp; wait \$sp
\$PY \$d/evalrun.py grade --set aime --data \$E/aime_2025/data/train-00000-of-00001.parquet --out \$R/aime.jsonl
\$PY \$d/evalrun.py grade --set lcb --data \$E/lcb/test6.jsonl --out \$R/lcb.jsonl --jobs 8
EOS
labjob_file run.sh "\$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "\$d/run.sh" "\$d" > \$d/results.txt 2>&1
rc=\$?
cp /mnt/md0/evals/runs/$label/*.graded.jsonl \$d/ 2>/dev/null
labjob_note summary "exit \$rc; \$(grep -a 'jsonl:\|gone\|failed\|exit [1-9]' \$d/results.txt | cut -c1-300 | tr '\n' ';' | cut -c1-2000)"
labjob_end
exit \$rc
EOF2
echo "wrote p_l9_eval_$label.sh"
