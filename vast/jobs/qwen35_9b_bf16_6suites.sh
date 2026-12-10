#!/usr/bin/env bash
# Remote job executed inside the rented Vast.ai GPU container by vast_burst.py.
# Inputs expected under ${IN_DIR:-/workspace/in}/vast_bundle/:
#   - llama-loop-9b-v2.bundle              (git bundle of our exact C++ runtime commit)
#   - qwen35-9b-loop-drgrpo-v2.gguf        (Looper sidecar, ~130 MiB)
#   - qwen35-9b-pantheon-v2_1-gates-p45.gguf (Pantheon + 768 GDNHeadGates @ 0.45/0.50, 34 MiB)
#   - prompts/
#       humaneval_plus_16k.jsonl           (164 @ 16K)
#       humaneval_pack_16k.jsonl           (164 @ 16K)
#       lcb_v6_16k.jsonl                   (175 @ 16K)
#       aime_24_25_26_32k.jsonl            ( 90 @ 32K)
#       bbh27_16k.jsonl                    (6511 @ 16K)
#       mmlu_pro_16k.jsonl                 (12032 @ 16K)
# Outputs written incrementally to ${RESULTS_DIR:-/workspace/results}/ (auto-synced back every 5 min).
set -euo pipefail

IN_DIR="${IN_DIR:-/workspace/in}"
RESULTS_DIR="${RESULTS_DIR:-/workspace/results}"
BUNDLE_DIR="$IN_DIR/vast_bundle_slim"
WORK_DIR="/workspace/work"
mkdir -p "$WORK_DIR" "$RESULTS_DIR"

log() { echo "[$(date '+%F %T')] [vast-job] $*"; }

log "=== Host hardware summary ==="
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
N_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
N_CPUS=$(nproc)
BUILD_JOBS="$N_CPUS"
if [ "$BUILD_JOBS" -gt 32 ]; then BUILD_JOBS=32; fi
THREADS_PER_GPU=$(( N_CPUS / N_GPUS ))
if [ "$THREADS_PER_GPU" -lt 2 ]; then THREADS_PER_GPU=2; fi
if [ "$THREADS_PER_GPU" -gt 8 ]; then THREADS_PER_GPU=8; fi
CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk 'NR==1{gsub(/[^0-9]/,""); print}')
log "Detected N_GPUS=$N_GPUS, N_CPUS=$N_CPUS, BUILD_JOBS=$BUILD_JOBS, THREADS_PER_GPU=$THREADS_PER_GPU, CUDA_ARCH=sm_${CUDA_ARCH}"

# 1. Minimal build dependencies (ephemeral container only)
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1 || ! command -v rsync >/dev/null 2>&1; then
  log "Installing cmake, ninja-build, git, curl, rsync, python3..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    build-essential cmake ninja-build git curl ca-certificates rsync python3 libcurl4-openssl-dev >/dev/null
fi

# 2. Unpack and build llama-loop-9b-v2 with CUDA + -march=native
SRC_DIR="$WORK_DIR/llama-loop-9b-v2"
BUILD_DIR="$SRC_DIR/build-cuda"
if [ ! -x "$BUILD_DIR/bin/llama-pantheon-eval" ]; then
  rm -rf "$SRC_DIR"
  if [ -f "$BUNDLE_DIR/llama-loop-9b-v2-src.tar.gz" ]; then
    log "Unpacking llama-loop-9b-v2-src.tar.gz..."
    mkdir -p "$SRC_DIR"
    tar -xzf "$BUNDLE_DIR/llama-loop-9b-v2-src.tar.gz" -C "$SRC_DIR"
    if [ -f "$BUNDLE_DIR/llama-loop-9b-v2.commit" ]; then
      log "Commit: $(cat "$BUNDLE_DIR/llama-loop-9b-v2.commit")"
    fi
  else
    log "Cloning llama-loop-9b-v2 from uploaded git bundle..."
    git clone "$BUNDLE_DIR/llama-loop-9b-v2.bundle" "$SRC_DIR"
    git -C "$SRC_DIR" rev-parse --short HEAD
  fi

  log "Building llama-pantheon-eval + test-pantheon (CUDA arch=${CUDA_ARCH}, -march=native, -j ${BUILD_JOBS})..."
  cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_CXX_FLAGS="-march=native" \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$BUILD_DIR" --target llama-pantheon-eval test-pantheon -j "$BUILD_JOBS"
fi

BIN="$BUILD_DIR/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

log "Running test-pantheon unit check..."
"$BIN/test-pantheon"

# 3. Download Qwen3.5-9B-BF16.gguf directly from Hugging Face onto local Vast NVMe (~2 min)
MODEL_GGUF="$WORK_DIR/Qwen3.5-9B-BF16.gguf"
MODEL_URL="https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-BF16.gguf"
if [ ! -f "$MODEL_GGUF" ] || [ "$(stat -c%s "$MODEL_GGUF")" -lt 17000000000 ]; then
  log "Downloading Qwen3.5-9B-BF16.gguf from Hugging Face..."
  curl -sS -C - -fL --retry 5 --retry-delay 5 -o "$MODEL_GGUF" "$MODEL_URL"
fi
log "Model ready: $(ls -lh "$MODEL_GGUF")"

LOOP_GGUF="$IN_DIR/qwen35-9b-loop-drgrpo-v2.gguf"
PANT_GGUF="$IN_DIR/qwen35-9b-pantheon-v2_1-gates-p45.gguf"
PDIR="$BUNDLE_DIR/prompts"
SHARDS_DIR="$WORK_DIR/shards"
mkdir -p "$SHARDS_DIR"

# 3b. 15-second CUDA-vs-Vulkan BF16 parity gate before burning any GPU hours
PARITY_IN="$BUNDLE_DIR/parity_2prompts.jsonl"
PARITY_OUT="$RESULTS_DIR/cuda_parity_check.jsonl"
if [ -f "$PARITY_IN" ] && [ ! -s "$PARITY_OUT" ]; then
  log "Running 2-prompt CUDA-vs-Vulkan BF16 parity gate on GPU 0..."
  CUDA_VISIBLE_DEVICES=0 "$BIN/llama-pantheon-eval" \
    -m "$MODEL_GGUF" -ngl 99 -c 20480 -fa on -ctk f16 -ctv f16 \
    -b 512 -ub 512 -t "$THREADS_PER_GPU" \
    --loop-adapter "$LOOP_GGUF" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
    --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
    --pantheon "$PANT_GGUF" --pantheon-effort medium --temp 0 \
    --pantheon-pre-thr 0.45 --pantheon-onset-thr 0.50 \
    --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
    --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
    --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
    --prompts "$PARITY_IN" --out "$PARITY_OUT"

  python3 - "$PARITY_IN" "$PARITY_OUT" <<'PY'
import json, pathlib, sys
ins = {json.loads(l)["id"]: json.loads(l) for l in pathlib.Path(sys.argv[1]).read_text().splitlines() if l.strip()}
outs = {json.loads(l)["id"]: json.loads(l) for l in pathlib.Path(sys.argv[2]).read_text().splitlines() if l.strip()}
assert len(outs) == len(ins), f"Expected {len(ins)} parity outputs, got {len(outs)}"
for cid, exp in ins.items():
    r = outs[cid]
    tail = r.get("text", "").split("</think>")[-1] if "</think>" in r.get("text", "") else ""
    print(f"[parity] {cid}: closed={r.get('closed_think')} dom={r.get('top_domain')} "
          f"tok={r.get('n_tokens')} (vk={exp['parity_vk_tokens']}) "
          f"avg_p={r.get('avg_passes',0):.2f} speed={r.get('tok_per_s',0):.1f} tok/s", flush=True)
    assert r.get("closed_think"), f"Parity FAIL: {cid} did not close </think>"
    assert r.get("top_domain") == exp["parity_expect_domain"], f"Parity FAIL: {cid} domain={r.get('top_domain')} != {exp['parity_expect_domain']}"
    assert exp["parity_expect_substr"] in tail, f"Parity FAIL: {cid} missing {exp['parity_expect_substr']!r} in answer"
    assert 1.05 <= r.get("avg_passes", 0) <= 3.95, f"Parity FAIL: {cid} avg_passes={r.get('avg_passes')} out of range"
    assert r.get("tok_per_s", 0) >= 25.0, f"Parity FAIL: {cid} speed={r.get('tok_per_s')} too slow (CUDA active?)"
print("[parity] CUDA-vs-Vulkan BF16 parity gate: ALL PASSED!", flush=True)
PY
fi

# 4. Shard each present suite round-robin across all N_GPUS for optimal load balance
SUITES=(
  "humaneval_plus_16k:20480"
  "humaneval_pack_16k:20480"
  "lcb_v6_16k:20480"
  "aime_24_25_26_32k:34816"
  "bbh27_16k:20480"
  "mmlu_pro_16k:20480"
)

python3 - "$PDIR" "$SHARDS_DIR" "$N_GPUS" "${SUITES[@]}" <<'PY'
import pathlib, sys
pdir = pathlib.Path(sys.argv[1])
sdir = pathlib.Path(sys.argv[2])
ngpu = int(sys.argv[3])
for spec in sys.argv[4:]:
    name = spec.split(":")[0]
    src = pdir / f"{name}.jsonl"
    if not src.exists():
        print(f"[shard] SKIP missing {src}", flush=True)
        continue
    lines = [l for l in src.read_text().splitlines() if l.strip()]
    buckets = [[] for _ in range(ngpu)]
    for idx, line in enumerate(lines):
        buckets[idx % ngpu].append(line)
    for g in range(ngpu):
        out = sdir / f"{name}.gpu{g}.jsonl"
        out.write_text("\n".join(buckets[g]) + ("\n" if buckets[g] else ""))
    print(f"[shard] {name}: {len(lines)} items -> {ngpu} shards ({[len(b) for b in buckets]})", flush=True)
PY

# 5. Launch 1 dedicated worker per GPU across all 6 suites (item-level auto-resume!)
run_gpu_worker() {
  local gpu="$1"
  export CUDA_VISIBLE_DEVICES="$gpu"
  local wlog="$RESULTS_DIR/worker_gpu${gpu}.log"
  exec > >(tee -a "$wlog") 2>&1

  echo "[$(date '+%F %T')] [gpu${gpu}] Worker starting (threads=${THREADS_PER_GPU})"
  for spec in "${SUITES[@]}"; do
    local name="${spec%%:*}"
    local ctx="${spec##*:}"
    local shard="$SHARDS_DIR/${name}.gpu${gpu}.jsonl"
    local out="$RESULTS_DIR/${name}.gpu${gpu}.jsonl"
    [ -s "$shard" ] || continue

    echo "[$(date '+%F %T')] [gpu${gpu}] === Suite ${name} (ctx=${ctx}) ==="
    "$BIN/llama-pantheon-eval" \
      -m "$MODEL_GGUF" -ngl 99 -c "$ctx" -fa on -ctk f16 -ctv f16 \
      -b 512 -ub 512 -t "$THREADS_PER_GPU" \
      --loop-adapter "$LOOP_GGUF" --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
      --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
      --pantheon "$PANT_GGUF" --pantheon-effort medium --temp 0 \
      --pantheon-pre-thr 0.45 --pantheon-onset-thr 0.50 \
      --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
      --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
      --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
      --prompts "$shard" --out "$out"
  done
  echo "[$(date '+%F %T')] [gpu${gpu}] ALL SUITES DONE."
}

PIDS=()
for ((g=0; g<N_GPUS; g++)); do
  run_gpu_worker "$g" &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done

# 6. Write final line-count manifest for easy verification after pull
wc -l "$RESULTS_DIR"/*.jsonl > "$RESULTS_DIR/MANIFEST.txt" 2>/dev/null || true
cat "$RESULTS_DIR/MANIFEST.txt" || true
log "All GPU workers exited (FAIL=$FAIL)."
exit "$FAIL"
