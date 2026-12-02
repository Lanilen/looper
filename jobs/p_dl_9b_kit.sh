# u/claude/p_dl_9b_kit: Download the 9B evaluation battery (~30 MB) and clean, benchmark-disjoint training corpora
# (~3.5 GB) to perseus (owner explicit go 2026-12-02).
# Destinations:
#   /mnt/md0/evals/             : aime_2024 (~0.1 MB), humanevalplus (~14 MB), mbppplus (~1.1 MB),
#                                 humanevalpack python (~0.3 MB), mmlu_pro (~4.2 MB)
#   /mnt/md0/evals-quarantine/  : Idavidrein/gpqa gpqa_diamond.csv (~1.5 MB, mode 700/600, isolated from mirror-perseus
#                                 and /srv/work per GPQA gating terms: never publish raw examples online)
#   /mnt/md0/looper-train/      : AI-MO/NuminaMath-1.5 (~531 MB), likaixin/TACO-verified (~1.9 GB),
#                                 TIGER-Lab/AceCode-87K (~1.0 GB), allenai/ai2_arc train (~0.6 MB)
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "download 9B eval battery (GPQA quarantined) and clean training corpora"
d=$(labjob_dir)
HF=$HOME/miniconda3/envs/localcoder/bin/hf
E=/mnt/md0/evals
Q=/mnt/md0/evals-quarantine
T=/mnt/md0/looper-train
mkdir -p "$E" "$T"
mkdir -p -m 700 "$Q"
cat > "$Q/QUARANTINE.txt" << 'QEOF'
QUARANTINED EVALUATION BENCHMARK (Idavidrein/gpqa - GPQA Diamond).
License: CC-BY-4.0 with anti-contamination gate:
"You agree to NOT reveal examples from this dataset in plain text or images online,
to reduce the risk of leakage into foundation model training corpora."
Rules:
- Keep mode 700/600, outside /srv/work and outside /mnt/md0/evals (not mirrored by mirror-perseus).
- Never print raw questions/choices to logs, docs, chat, or git; log aggregate scores and opaque IDs only.
- Never include in any training set.
QEOF
chmod 600 "$Q/QUARANTINE.txt"

dl() {
  local repo="$1" dst="$2"; shift 2
  echo "=== $repo -> $dst ===" >> "$d/download.log"
  if "$HF" download --repo-type dataset "$repo" --local-dir "$dst" "$@" >> "$d/download.log" 2>&1; then
    echo "OK $repo" >> "$d/download.log"
  else
    echo "FAILED $repo" >> "$d/download.log"
  fi
}

# 1. Public eval battery -> /mnt/md0/evals
dl HuggingFaceH4/aime_2024 "$E/aime_2024" --include "data/*.parquet"
dl evalplus/humanevalplus "$E/humanevalplus" --include "data/*.parquet"
dl evalplus/mbppplus "$E/mbppplus" --include "data/*.parquet"
dl bigcode/humanevalpack "$E/humanevalpack" --include "python/*.parquet"
dl TIGER-Lab/MMLU-Pro "$E/mmlu_pro" --include "data/*.parquet"

# 2. Quarantined GPQA Diamond -> /mnt/md0/evals-quarantine/gpqa (mode 700/600)
mkdir -p -m 700 "$Q/gpqa"
dl Idavidrein/gpqa "$Q/gpqa" --include "gpqa_diamond.csv"
chmod 700 "$Q" "$Q/gpqa"
find "$Q/gpqa" -type f -exec chmod 600 {} +

# 3. Clean training corpora -> /mnt/md0/looper-train
dl AI-MO/NuminaMath-1.5 "$T/numina_math_15" --include "data/*.parquet"
dl likaixin/TACO-verified "$T/taco_verified" --include "*.parquet"
dl TIGER-Lab/AceCode-87K "$T/acecode_87k" --include "data/*.parquet"
dl allenai/ai2_arc "$T/ai2_arc" --include "*/train-*.parquet"

n_fail=$(grep -c '^FAILED ' "$d/download.log" || true)
n_ok=$(grep -c '^OK ' "$d/download.log" || true)
du_summary=$(du -sh "$E" "$Q" "$T" 2>/dev/null | tr '\n' '; ')
labjob_note summary "ok=$n_ok failed=$n_fail; $du_summary"
labjob_end
[ "$n_fail" -eq 0 ]
