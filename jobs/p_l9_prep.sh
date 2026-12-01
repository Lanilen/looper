# u/claude/p_l9_prep: the looped 9B's baseline prep on perseus (the user 12-01: "Yes, start baseline").
#   1 eval sets (no grant): MathArena/aime_2025 (30 problems, 14 KB) and livecodebench/code_generation_lite test6.jsonl
#     (LiveCodeBench v6's new problems, 128 MB), pinned revisions, to /mnt/md0/evals
#   2 GGUFs (loop9b grant: the converter imports the pen venv's ROCm PyTorch): Qwen3.8-9B-Distill BF16 with its MTP layer
#     (the fork's converter, polaris 943f1de7d), then Q8_0 and Q4_K_M (no imatrix) with llama-quantize
set -uo pipefail
. ~/lab-jobs/lib/labjob.sh
labjob_begin "qwen3.8-9b-distill gguf + evals"
d=$(labjob_dir)
E=/mnt/md0/evals; M=/mnt/md0/models/qwen3.8-9b-distill; L=$HOME/src/llama.cpp; HF=$HOME/miniconda3/envs/localcoder/bin/hf
labjob_code "llama.cpp" "$L"
mkdir -p $E/aime_2025 $E/lcb
$HF download MathArena/aime_2025 --repo-type dataset --revision c94da77eb22bbd6439e62a323bec18493a421302 --local-dir $E/aime_2025 > $d/dl-aime.log 2>&1 || { echo "aime download failed"; tail $d/dl-aime.log; exit 1; }
$HF download livecodebench/code_generation_lite test6.jsonl --repo-type dataset --revision 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 --local-dir $E/lcb > $d/dl-lcb.log 2>&1 || { echo "lcb download failed"; tail $d/dl-lcb.log; exit 1; }
ls -la $E/aime_2025/data $E/lcb | tee $d/evals.txt
cat > $d/run.sh << EOS
set -uo pipefail
cd $M
$HOME/venvs/pen/bin/python $L/convert_hf_to_gguf.py $M --outtype bf16 --outfile $M/Qwen3.8-9B-Distill-BF16.gguf > $d/convert.log 2>&1 || { echo "convert failed"; tail -30 $d/convert.log; exit 1; }
for q in Q8_0 Q4_K_M; do
  $L/build-vk/bin/llama-quantize $M/Qwen3.8-9B-Distill-BF16.gguf $M/Qwen3.8-9B-Distill-\$q.gguf \$q > $d/quant-\$q.log 2>&1 || { echo "quantize \$q failed"; tail $d/quant-\$q.log; exit 1; }
done
ls -la $M/*.gguf
EOS
labjob_file run.sh "$d/run.sh"
labjob_run card run --task loop9b --config b --max-wait 2h -- bash "$d/run.sh" > $d/results.txt 2>&1
rc=$?
labjob_note summary "exit $rc; $(grep -a 'gguf\|failed' $d/results.txt | awk '{print $NF, $5}' | tr '\n' ' ' | cut -c1-600); nextn: $(grep -a -i -m2 'nextn\|mtp' $d/convert.log | cut -c1-200 | tr '\n' ' ')"
labjob_end
exit $rc
