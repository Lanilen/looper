# u/claude/p_ablate_skip_state_guard: Controlled 4-arm ablation of SkipGateHead state-drift guard on stage1_shared_gdn_v2.
# Isolates skip-rate/threshold vs state-drift supervision (--skip-max-rel-shift + boundary guard):
#   Arm 0 (on disk): SkipGate OFF (halt098+o015) -> GSM8K 64.6% (19 cut), MMLU-Pro 59.4% (20 cut)
#   Arm 1 (on disk): Logit-only SkipGate skip85/t95 (~45-50% skip) -> GSM8K 62.5% (24 cut), MMLU-Pro 46.9% (25 cut)
#   Arm 2 (new):     Logit-only SkipGate at matched ~25-30% skip (auto-calibrated from evalsettle)
#   Arm 3 (new):     State-drift-guarded SkipGate (--skip-only, max_rel_shift=p50 of logit_settled) at matched ~25-30% skip
#                    + true B=1 12-item GSM8K wall-clock check!
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
MODEL_CFG="${MODEL_CFG:-configs/qwen35-9b.env}"
cd ~/src/looper
. "$MODEL_CFG"
labjob_begin "SkipGate ablation: threshold vs state-drift guard (--skip-max-rel-shift) on stage1_shared_gdn_v2" "$MODEL_HF"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"

cat > "$d/run.sh" << EOS
set -euo pipefail
d=\$1
cd ~/src/looper
. "$MODEL_CFG"
M="$MODEL_HF"
BASE_A="$RUNS_DIR/stage1_shared_gdn_v2/adapter-600.safetensors"
OUT_DIR="$RUNS_DIR/stage1_shared_gdn_v2_skip_rs"
RG=/mnt/md0/evals/runs/q35_9b_hf_think_gsm48
RML=/mnt/md0/evals/runs/q35_9b_hf_think_mmlu32
mkdir -p "\$OUT_DIR" "\$RG" "\$RML"

echo "\$(date '+%F %T') === Step 1: Audit rel_shift distribution & fine Pareto on base stage1_shared_gdn_v2 ==="
bash ~/src/looper/bin/looper-env -m looper.evalsettle \
  --model "\$M" --adapter "\$BASE_A" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --t-max "$T_MAX" --max-len "$MAX_LEN" --eps "0.05,0.02,0.10" \
  --out "\$OUT_DIR/audit_base.json"

# Pick RS_THR = p50 of logit_settled tokens (clamped to [0.12, 0.22]) so we drop the top half of state-drifting false-easy tokens,
# and pick BASE_THR_30 = threshold on base logit-only SkipGate giving closest to ~28% T=1 skip rate.
read -r RS_THR BASE_THR_30 < <(HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python -c '
import json, sys
d = json.load(open(sys.argv[1]))
ls = d.get("rel_shift_summary", {}).get("logit_settled", {})
p50 = float(ls.get("p50", 0.18))
rs_thr = round(max(0.12, min(0.22, p50)), 4)
rows = [r for r in d.get("skip_pareto", []) if r["halt_thr"] == 0.98 and r["skip_thr"] != "off"]
best = min(rows, key=lambda r: abs(r["t1_skip_rate"] - 0.28))
print(rs_thr, best["skip_thr"])
' "\$OUT_DIR/audit_base.json")
echo "CALIBRATED_BASE: RS_THR=\$RS_THR BASE_THR_30=\$BASE_THR_30"

echo "\$(date '+%F %T') === Step 2: Frozen --skip-only re-fit with --skip-max-rel-shift \$RS_THR -> \$OUT_DIR ==="
bash ~/src/looper/bin/looper-env -m looper.train \
  --model "\$M" \
  --init-adapter "\$BASE_A" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --out "\$OUT_DIR" --t-max "$T_MAX" --shared-gdn \
  --skip-only --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 --halt-eps 0.05 \
  --skip-max-rel-shift "\$RS_THR" \
  --ret-frac 0.0 --lam-kl 0.0 --skip-init-eval \
  --steps 200 --batch 1 --accum 4 \
  --max-len "$MAX_LEN" --max-tokens "$MAX_TOKENS" \
  --eval-every 999999 --telemetry-every 50 --ckpt-every 100 --seed 101

RS_A="\$OUT_DIR/adapter-200.safetensors"

echo "\$(date '+%F %T') === Step 3: Audit state-drift-guarded SkipGateHead -> audit_rs.json ==="
bash ~/src/looper/bin/looper-env -m looper.evalsettle \
  --model "\$M" --adapter "\$RS_A" \
  --traces "$TRACES_JSONL" --val-traces "$VAL_TRACES" \
  --t-max "$T_MAX" --max-len "$MAX_LEN" --eps "0.05,0.02,0.10" \
  --skip-max-rel-shift "\$RS_THR" \
  --out "\$OUT_DIR/audit_rs.json"

RS_THR_30=\$(HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python -c '
import json, sys
d = json.load(open(sys.argv[1]))
rows = [r for r in d.get("skip_pareto", []) if r["halt_thr"] == 0.98 and r["skip_thr"] != "off"]
best = min(rows, key=lambda r: abs(r["t1_skip_rate"] - 0.28))
print(best["skip_thr"])
' "\$OUT_DIR/audit_rs.json")
echo "CALIBRATED_RS: RS_THR_30=\$RS_THR_30"

echo "\$(date '+%F %T') === Arm 2 (threshold-only): GSM8K-48 + MMLU-Pro-32 | base skip85 / think=\$BASE_THR_30 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "\$M" \
  --out "\$RG/gsm48_sgdn_v2_ablate_arm2_thr.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "\$BASE_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think "\$BASE_THR_30" --halt-thr 0.98 --omega 0.15

bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "\$M" \
  --out "\$RML/mmlu32_sgdn_v2_ablate_arm2_thr.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "\$BASE_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think "\$BASE_THR_30" --halt-thr 0.98 --omega 0.15

echo "\$(date '+%F %T') === Arm 3 (state-drift guard): GSM8K-48 + MMLU-Pro-32 | rs_guard skip85 / think=\$RS_THR_30 ==="
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "\$M" \
  --out "\$RG/gsm48_sgdn_v2_ablate_arm3_rs.jsonl" \
  --limit 48 --samples 1 --par 8 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "\$RS_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think "\$RS_THR_30" --halt-thr 0.98 --omega 0.15

bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set mmlu_pro --mmlu-slice 500 --mode think --backend hf --model "\$M" \
  --out "\$RML/mmlu32_sgdn_v2_ablate_arm3_rs.jsonl" \
  --limit 32 --samples 1 --par 8 --max-tokens 4096 --temp 0 --jobs 8 \
  --adapter "\$RS_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think "\$RS_THR_30" --halt-thr 0.98 --omega 0.15

echo "\$(date '+%F %T') === TRUE B=1 CHECK (Arm 3): gsm8k/think-12 | rs_guard ==="
t0=\$(date +%s)
bash ~/src/looper/bin/looper-env eval/eval9b.py run \
  --set gsm8k --mode think --backend hf --model "\$M" \
  --out "\$RG/gsm12_sgdn_v2_b1_arm3_rs.jsonl" \
  --limit 12 --samples 1 --par 1 --max-tokens 2048 --temp 0 --jobs 8 \
  --adapter "\$RS_A" --hf-mode loop --T 4 --skip-thr 0.85 --skip-thr-think "\$RS_THR_30" --halt-thr 0.98 --omega 0.15
echo "TRUE_B1_WALL v2_arm3_rs=\$(( \$(date +%s) - t0 ))s"

echo "=== 4-ARM SKIPGATE ABLATION SUMMARY ==="
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" ~/venvs/loop/bin/python eval/eval9b.py summary \
  "\$RG/gsm48_sgdn_v2_h98_o015.graded.jsonl" \
  "\$RG/gsm48_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "\$RG/gsm48_sgdn_v2_ablate_arm2_thr.graded.jsonl" \
  "\$RG/gsm48_sgdn_v2_ablate_arm3_rs.graded.jsonl" \
  "\$RML/mmlu32_sgdn_v2_h98_o015.graded.jsonl" \
  "\$RML/mmlu32_sgdn_v2_skip85_t95_h98_o015.graded.jsonl" \
  "\$RML/mmlu32_sgdn_v2_ablate_arm2_thr.graded.jsonl" \
  "\$RML/mmlu32_sgdn_v2_ablate_arm3_rs.graded.jsonl" \
  "\$RG/gsm12_sgdn_v2_b1_skip_off.graded.jsonl" \
  "\$RG/gsm12_sgdn_v2_b1_skip85_t95.graded.jsonl" \
  "\$RG/gsm12_sgdn_v2_b1_arm3_rs.graded.jsonl"

cp "\$OUT_DIR/audit_base.json" "\$OUT_DIR/audit_rs.json" "\$d/" 2>/dev/null || true
EOS

labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --max-wait 12h -- bash "$d/run.sh" "$d" > "$d/results.txt" 2>&1
rc=$?
cp /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm*_ablate_*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_gsm48/gsm12_sgdn_v2_b1_arm3_*.graded.jsonl \
   /mnt/md0/evals/runs/q35_9b_hf_think_mmlu32/mmlu32_*_ablate_*.graded.jsonl "$d/" 2>/dev/null || true
labjob_note summary "exit=$rc; $(grep -a -E 'CALIBRATED_|SkipGateHead AUROC:|ablate_arm|b1_arm3|TRUE_B1_WALL' "$d/results.txt" | tail -14 | tr '\n' '; ' | cut -c1-1800)"
labjob_end
exit "$rc"
