#!/usr/bin/env bash
# 2026-12-11 (free): copy the weights of every model the paper's code loads into the paper package (the HF cache is being cleared):
# the scouts, the embedding model and the baselines' encoders from the HF cache (exact cached revision), and Qwen3-14B from
# /mnt/llmd/base_models. Checks each copied LFS blob against its sha256 name, adds the new files to SHA256SUMS, refreshes LINKS.
# Run on eai: SUBMIT=1 bash copy_models_to_package.sh
set -euo pipefail
A=/mnt/llmd/results/exps/aristides; P=$A/scout_paper_package_20261210; HF=/home/toolkit/.cache/huggingface/hub; L=$P/models_copy.log
if [[ ${SUBMIT:-0} == 1 ]]; then
  make -C /home/toolkit/PipelineRL-SWE job JOB_NAME=rel_models ENV=pipeline-rl CONDA_EXE=/opt/conda/bin/conda SNAPSHOT=0 GPU=0 GPU_MEM=0 CPU=8 CPU_MEM=32 \
    COMMAND="bash /home/toolkit/PipelineRL-SWE/launchers/release/copy_models_to_package.sh > $L 2>&1; echo EXIT \$? >> $L" 2>&1 \
    | grep -oE "QUEUING|RUNNING|[Ee]rror.*" | head -1
  exit 0
fi
set -x; date -u
MODELS="Qwen--Qwen3-4B-Instruct-2507 Qwen--Qwen3-0.6B Qwen--Qwen3-1.7B Qwen--Qwen3-4B Qwen--Qwen3-8B microsoft--Phi-4-mini-instruct
        ibm-granite--granite-3.3-2b-instruct HuggingFaceTB--SmolLM2-1.7B-Instruct Qwen--Qwen3-Embedding-4B distilbert-base-uncased
        bert-base-uncased sentence-transformers--all-mpnet-base-v2"
mkdir -p $P/hf/hub $P/hf/base_models
for m in $MODELS; do rsync -a $HF/models--$m $P/hf/hub/; done
rsync -a /mnt/llmd/base_models/Qwen3-14B $P/hf/base_models/

# hash the new files; LFS blobs are named by their sha256, so a bad copy shows up as a mismatch
cd $P
{ for m in $MODELS; do find ./hf/hub/models--$m -type f; done; find ./hf/base_models/Qwen3-14B -type f; } | sort > models_files.txt
xargs -a models_files.txt -d '\n' -P 8 -n 16 sha256sum | sort -k2 > models_sums.txt
python3 - <<'PY'
import os, re
bad = ok = 0
for l in open("models_sums.txt"):
    h, f = l.rstrip("\n").split("  ", 1); n = os.path.basename(f)
    if "/blobs/" in f and re.fullmatch(r"[0-9a-f]{64}", n):
        if n == h: ok += 1
        else: bad += 1; print("MISMATCH", f)
print("LFS blobs verified:", ok, "mismatched:", bad)
d = {l.split("  ", 1)[1]: l for l in open("SHA256SUMS")}
for l in open("models_sums.txt"): d[l.split("  ", 1)[1]] = l
open("SHA256SUMS", "w").writelines(sorted(d.values(), key=lambda l: l.split("  ", 1)[1]))
print("SHA256SUMS lines:", len(d))
PY
grep "hf/base_models/Qwen3-14B/.*safetensors" models_sums.txt > hf/base_models/Qwen3-14B.safetensors.sha256
find . -type l -printf "%p -> %l\n" | sort > LINKS
echo -n "broken links: "; find . -xtype l | wc -l
rm -f models_files.txt models_sums.txt
du -sh --apparent-size $P/hf; date -u; echo MODELS_DONE
