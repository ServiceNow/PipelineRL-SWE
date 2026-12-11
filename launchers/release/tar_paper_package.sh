#!/usr/bin/env bash
# 2026-12-11 (free): pack the paper package into one uncompressed tar for the eai data push (links stay links), with its sha256
# and a check that the tar lists every file, folder and link of the package. Run on eai: SUBMIT=1 bash tar_paper_package.sh
set -euo pipefail
A=/mnt/llmd/results/exps/aristides; N=scout_paper_package_20261210; T=$A/$N.tar; L=$A/$N.tar.log
if [[ ${SUBMIT:-0} == 1 ]]; then
  make -C /home/toolkit/PipelineRL-SWE job JOB_NAME=rel_tar ENV=pipeline-rl CONDA_EXE=/opt/conda/bin/conda SNAPSHOT=0 GPU=0 GPU_MEM=0 CPU=8 CPU_MEM=32 \
    COMMAND="bash /home/toolkit/PipelineRL-SWE/launchers/release/tar_paper_package.sh > $L 2>&1; echo EXIT \$? >> $L" 2>&1 \
    | grep -oE "QUEUING|RUNNING|[Ee]rror.*" | head -1
  exit 0
fi
set -x; date -u
[[ -e $T ]] && { echo "$T exists"; exit 1; }
tar -C $A -cf $T.partial $N && mv $T.partial $T
in_dir=$(cd $A && find $N | wc -l); in_tar=$(tar -tf $T | sed 's#/$##' | sort -u | wc -l)
echo "entries: package $in_dir, tar $in_tar"; [[ $in_dir -eq $in_tar ]] && echo "TAR_COMPLETE" || echo "TAR_INCOMPLETE"
( cd $A && sha256sum $N.tar > $N.tar.sha256 ); cat $T.sha256
ls -la $T; date -u; echo TAR_DONE
