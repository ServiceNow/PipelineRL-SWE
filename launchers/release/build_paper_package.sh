#!/usr/bin/env bash
# 2026-12-10 (free): build the self-contained archive of everything behind the Scout Before You Route paper, for the move to the
# other cluster. Copies (never moves) into $P; rewrites absolute links into relative ones inside the package; records the exact
# environment; writes SHA256SUMS. Run on eai: bash build_paper_package.sh (or submit with SUBMIT=1).
set -euo pipefail
A=/mnt/llmd/results/exps/aristides; P=$A/scout_paper_package_20261210; M=$A/migration_20261210; L=$P/build.log
E=/home/toolkit/.conda/envs/pipeline-rl; HF=/home/toolkit/.cache/huggingface
if [[ ${SUBMIT:-0} == 1 ]]; then
  make -C /home/toolkit/PipelineRL-SWE job JOB_NAME=rel_package ENV=pipeline-rl CONDA_EXE=/opt/conda/bin/conda SNAPSHOT=0 GPU=0 GPU_MEM=0 CPU=8 CPU_MEM=32 \
    COMMAND="bash /home/toolkit/PipelineRL-SWE/launchers/release/build_paper_package.sh > $P.build_stdout.log 2>&1; echo EXIT \$? >> $P.build_stdout.log" 2>&1 \
    | grep -oE "QUEUING|RUNNING|[Ee]rror.*" | head -1
  exit 0
fi
mkdir -p $P; exec > >(tee -a $L) 2>&1; set -x; date -u

# 1. data: the paper's folders of reason/ (paper_dirs_union.txt), the pinned and anchor roots, the release export, the checks
mkdir -p $P/data/reason
rsync -a -r --files-from=$M/paper_dirs_union.txt $A/reason/ $P/data/reason/
for r in reason_pinned reason_anchor; do mkdir -p $P/data/$r          # mirrors of reason/: real folders, links for the paper's folders only
  for d in $A/$r/*; do n=$(basename $d)
    if [[ -L $d ]]; then grep -qx "$n" $M/paper_dirs_union.txt && ln -sfn ../reason/$n $P/data/$r/$n || true
    else rsync -a $d $P/data/$r/; fi
  done
done
rsync -a $A/release_data_20261123 $P/data/
rsync -a --exclude venv_v2 --exclude venv_audit $A/release_check_20261123 $P/data/

# 2. code: full git history as bundles, plus the working trees (untracked results included)
mkdir -p $P/code
git -C /home/toolkit/scout-before-you-route bundle create $P/code/scout-before-you-route.bundle --all
git -C /home/toolkit/PipelineRL-SWE bundle create $P/code/PipelineRL-SWE.bundle --all
X=(--exclude .git --exclude .env --exclude '.env.*' --exclude '*.secret' --exclude .secrets --exclude __pycache__)
rsync -a "${X[@]}" /home/toolkit/scout-before-you-route $P/code/
rsync -a "${X[@]}" --exclude tapedata.sqlite --exclude wandb /home/toolkit/PipelineRL-SWE $P/code/

# 3. Hugging Face: the benchmark snapshots the prompt rebuild reads, jina (its remote code too), and a manifest of every model
mkdir -p $P/hf/hub
for d in livecodebench--code_generation_lite codeparrot--apps ReactiveAI--codeparrot-apps-reupload bigcode--bigcodebench deepmind--code_contests \
         KbsdJames--Omni-MATH reliable-agents--Omni-MATH-500 TIGER-Lab--MMLU-Pro di-zhang-fdu--AIME_1983_2024 m-a-p--SuperGPQA BBEH--bbeh; do
  rsync -a $HF/hub/datasets--$d $P/hf/hub/
done
rsync -a $HF/hub/models--jinaai--jina-embeddings-v2-base-code $HF/hub/models--jinaai--jina-bert-v2-qk-post-norm $P/hf/hub/
rsync -a $HF/modules $P/hf/
( cd $HF/hub && for m in models--*; do printf "%s\t%s\n" "${m#models--}" "$(cat $m/refs/main 2>/dev/null || echo '?')"; done ) | sed 's/--/\//' > $P/hf/model_revisions.tsv

# 4. environment: exact versions and builds, the hardware, and the whole paper environment as an archive
mkdir -p $P/env
/opt/conda/bin/conda list -p $E --explicit --md5 > $P/env/conda_explicit_pipeline-rl.txt || true
/opt/conda/bin/conda list -p $E > $P/env/conda_list_pipeline-rl.txt || true
/opt/conda/bin/conda env export -p $E > $P/env/conda_env_pipeline-rl.yaml || true
( cd / && $E/bin/python3 -m pip freeze --all ) > $P/env/pip_freeze_pipeline-rl.txt
cp $A/release_check_20261123/venv_v2_build/freeze.txt $P/env/pip_freeze_new_pins.txt
cp /home/toolkit/scout-before-you-route/requirements.txt $P/env/requirements_release.txt
{ $E/bin/python3 -VV; uname -a; cat /etc/os-release; lscpu; nvidia-smi 2>/dev/null || true
  $E/bin/python3 -c "import numpy; numpy.show_config()"
  $E/bin/python3 -c "from threadpoolctl import threadpool_info; import numpy, json; print(json.dumps(threadpool_info(), indent=1))"
} > $P/env/system.txt 2>&1
tar -C $(dirname $E) -cf $P/env/pipeline-rl_env.tar $(basename $E)

# 5. notes: the Claude memory notes for this project
rsync -a /home/toolkit/.claude/projects/-home-toolkit-PipelineRL-SWE/memory $P/notes/

# 6. absolute links -> relative ones inside the package; report anything that still points outside
$E/bin/python3 - "$P" "$A" <<'PY'
import os, sys
P, A = sys.argv[1], sys.argv[2]
roots = {A + "/reason/": P + "/data/reason/", A + "/reason_pinned/": P + "/data/reason_pinned/", A + "/reason_anchor/": P + "/data/reason_anchor/",
         A + "/release_check_20261123/": P + "/data/release_check_20261123/", A + "/release_data_20261123/": P + "/data/release_data_20261123/",
         "/home/toolkit/scout-before-you-route/": P + "/code/scout-before-you-route/", "/home/toolkit/PipelineRL-SWE/": P + "/code/PipelineRL-SWE/"}
fixed = bad = 0
for root, ds, fs in os.walk(P):
    for f in ds + fs:
        q = os.path.join(root, f)
        if not os.path.islink(q): continue
        t = os.readlink(q)
        if not os.path.isabs(t):
            if not os.path.exists(q): print("DANGLING", os.path.relpath(q, P), t); bad += 1
            continue
        for a, p in roots.items():
            if t.startswith(a):
                new = os.path.relpath(p + t[len(a):], os.path.dirname(q)); os.remove(q); os.symlink(new, q); fixed += 1
                if not os.path.exists(q): print("DANGLING", os.path.relpath(q, P), t); bad += 1
                break
        else:
            print("OUTSIDE", os.path.relpath(q, P), t); bad += 1
print("links rewritten", fixed, "problems", bad)
PY

# 7. checksums of every file (links listed with their targets)
( cd $P && find . -type f ! -name SHA256SUMS ! -name build.log -print0 | sort -z | xargs -0 -P 8 -n 64 sha256sum | sort -k2 > SHA256SUMS
  find . -type l -printf "%p -> %l\n" | sort > LINKS )
du -sh --apparent-size $P; date -u; echo PACKAGE_DONE
