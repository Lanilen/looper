# u/claude/p_export_9b_gguf_sidecars: CPU-only export of both 9B GGUF v3 sidecars for llama-loop-pantheon-preview:
#   1. qwen35-9b-loop-drgrpo-v2.gguf  (Dr.GRPO v2 step-40 + frozen SkipGateHead, core [12,20), coda [20,24), d=4096)
#   2. qwen35-9b-pantheon-v2.gguf     (9B Olympus+Dodekatheon+Delphi, anchor_layer=11, monitor_layer=19,
#                                      has_trained_depth=false guardrail, artemis/hephaestus=0 rewinds)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "Export 9B Loop + Pantheon v2 GGUF v3 sidecars (CPU-only, anchor=11 monitor=19)" "/mnt/md0/models/qwen3.5-9b"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_code "pantheon" "$HOME/src/pantheon"

cat > "$d/run.sh" << 'EOS'
set -euo pipefail
d=$1
export HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export PYTHONPATH="$HOME/src/pantheon:$HOME/src/looper:${PYTHONPATH:-}"
PY="$HOME/venvs/loop/bin/python"

LOOP_IN=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors
LOOP_OUT=/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/qwen35-9b-loop-drgrpo-v2.gguf
PAN_IN=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle
PAN_OUT=/mnt/md0/looper-runs/qwen35-9b/pantheon_v2/bundle/qwen35-9b-pantheon-v2.gguf

echo "$(date '+%F %T') === 1. Exporting 9B Loop GGUF sidecar -> $LOOP_OUT ==="
"$PY" "$HOME/src/llama-loop-pantheon-preview/tools/recurrent-loop/export_loop_gguf.py" \
  --adapter "$LOOP_IN" \
  --out "$LOOP_OUT" \
  --base-name "Qwen3.5-9B"

echo "$(date '+%F %T') === 2. Exporting 9B Pantheon v2 GGUF sidecar (anchor=11, monitor=19, depth_back=0) -> $PAN_OUT ==="
"$PY" - "$PAN_IN" "$PAN_OUT" << 'PYEOF'
import json, shutil, sys, tempfile
from pathlib import Path
from pantheon.export_gguf import export_pantheon_gguf

src = Path(sys.argv[1])
out = Path(sys.argv[2])
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td) / "bundle"
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("*.gguf"))
    # Force has_trained_depth=False because 9B strict_pre peaked at epoch 3 (depth_macro_acc=0.3333, collapsed to depth=2)
    bm_path = tmp / "strict_pre" / "bundle.json"
    bm = json.loads(bm_path.read_text())
    bm["has_trained_depth"] = False
    bm_path.write_text(json.dumps(bm, indent=2))
    info = export_pantheon_gguf(tmp, out, anchor_layer=11, monitor_layer=19, base_name="Qwen3.5-9B")
    print("PANTHEON_GGUF_EXPORT:", json.dumps(info))
PYEOF

ls -lh "$LOOP_OUT" "$PAN_OUT"
EOS

labjob_file run.sh "$d/run.sh"
labjob_run bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(grep -aE 'PANTHEON_GGUF_EXPORT|qwen35-9b-.*\.gguf' "$d/results.txt" | tail -6 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
