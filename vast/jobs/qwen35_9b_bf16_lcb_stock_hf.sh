#!/usr/bin/env bash
# Remote job executed inside the rented Vast.ai 4x RTX 5090 container by vast_burst.py.
# Pure stock Qwen3.5-9B-BF16 baseline (no loop adapter, no Pantheon) on LiveCodeBench v6
# test6.jsonl (175 items @ 32K) using official HF coding thinking settings (temp=0.6, top_p=0.95, top_k=20, pp=0.0).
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

# 2. Unpack and build llama-pantheon-eval with CUDA + -march=native
SRC_DIR="$WORK_DIR/llama-loop-9b-v2"
BUILD_DIR="$SRC_DIR/build-cuda"
if [ ! -x "$BUILD_DIR/bin/llama-pantheon-eval" ]; then
  rm -rf "$SRC_DIR"
  if [ -f "$BUNDLE_DIR/llama-loop-9b-v2-src.tar.gz" ]; then
    log "Unpacking llama-loop-9b-v2-src.tar.gz..."
    mkdir -p "$SRC_DIR"
    tar -xzf "$BUNDLE_DIR/llama-loop-9b-v2-src.tar.gz" -C "$SRC_DIR"
  else
    log "Cloning llama-loop-9b-v2 from uploaded git bundle..."
    git clone "$BUNDLE_DIR/llama-loop-9b-v2.bundle" "$SRC_DIR"
  fi

  log "Building llama-pantheon-eval (CUDA arch=${CUDA_ARCH}, -march=native, -j ${BUILD_JOBS})..."
  cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_CXX_FLAGS="-march=native" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$BUILD_DIR" --target llama-pantheon-eval -j "$BUILD_JOBS"
fi

BIN="$BUILD_DIR/bin"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"

# 3. Download Qwen3.5-9B-BF16.gguf directly onto local NVMe (with hf-mirror fallback)
MODEL_GGUF="$WORK_DIR/Qwen3.5-9B-BF16.gguf"
MODEL_URL="https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-BF16.gguf"
MIRROR_URL="https://hf-mirror.com/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-BF16.gguf"
if [ ! -f "$MODEL_GGUF" ] || [ "$(stat -c%s "$MODEL_GGUF")" -lt 17000000000 ]; then
  log "Downloading Qwen3.5-9B-BF16.gguf from Hugging Face..."
  if ! curl -sS -C - -fL --retry 3 --retry-delay 5 --speed-limit 2000000 --speed-time 60 -o "$MODEL_GGUF" "$MODEL_URL"; then
    log "Primary HF slow/failed; retrying via hf-mirror.com..."
    curl -sS -C - -fL --retry 5 --retry-delay 5 --speed-limit 2000000 --speed-time 60 -o "$MODEL_GGUF" "$MIRROR_URL"
  fi
fi
log "Model ready: $(ls -lh "$MODEL_GGUF")"

PROMPT_SRC="$IN_DIR/lcb_v6_32k_stock_hf.jsonl"
SHARDS_DIR="$WORK_DIR/shards"
mkdir -p "$SHARDS_DIR"

# 4. Shard 175 items round-robin across all N_GPUS (balances Easy/Med/Hard evenly!)
python3 - "$PROMPT_SRC" "$SHARDS_DIR" "$N_GPUS" <<'PY'
import pathlib, sys
src = pathlib.Path(sys.argv[1])
sdir = pathlib.Path(sys.argv[2])
ngpu = int(sys.argv[3])
assert src.exists(), f"Missing {src}"
lines = [l for l in src.read_text().splitlines() if l.strip()]
buckets = [[] for _ in range(ngpu)]
for idx, line in enumerate(lines):
    buckets[idx % ngpu].append(line)
for g in range(ngpu):
    out = sdir / f"lcb_v6_32k_stock_hf.gpu{g}.jsonl"
    out.write_text("\n".join(buckets[g]) + ("\n" if buckets[g] else ""))
print(f"[shard] lcb_v6_32k_stock_hf: {len(lines)} items -> {ngpu} shards ({[len(b) for b in buckets]})", flush=True)
PY

# 5. Launch 1 dedicated stock BF16 worker per GPU (no loop adapter, --pantheon-effort off)
run_gpu_worker() {
  local gpu="$1"
  export CUDA_VISIBLE_DEVICES="$gpu"
  local wlog="$RESULTS_DIR/worker_gpu${gpu}.log"
  exec > >(tee -a "$wlog") 2>&1

  local shard="$SHARDS_DIR/lcb_v6_32k_stock_hf.gpu${gpu}.jsonl"
  local out="$RESULTS_DIR/lcb_v6_32k_stock_hf.gpu${gpu}.jsonl"
  [ -s "$shard" ] || return 0

  echo "[$(date '+%F %T')] [gpu${gpu}] === Stock Qwen3.5-9B-BF16 LCB v6 test6 @ 32K (HF coding: temp=0.6, top_p=0.95, top_k=20, pp=0.0) ==="
  "$BIN/llama-pantheon-eval" \
    -m "$MODEL_GGUF" -ngl 99 -c 35840 -fa on -ctk f16 -ctv f16 \
    -b 512 -ub 512 -t "$THREADS_PER_GPU" \
    --pantheon-effort off \
    --prompts "$shard" --out "$out"

  echo "[$(date '+%F %T')] [gpu${gpu}] DONE."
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

wc -l "$RESULTS_DIR"/*.jsonl > "$RESULTS_DIR/MANIFEST.txt" 2>/dev/null || true
cat "$RESULTS_DIR/MANIFEST.txt" || true
log "All GPU workers exited (FAIL=$FAIL)."
exit "$FAIL"
