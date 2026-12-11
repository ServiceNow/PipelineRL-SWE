#!/usr/bin/env bash
# 2026-12-10 (free): build the release's new-pin environment on eai (security scan fixes), audit it, smoke-test the GPU stack.
# Smoke test: prints SMOKE_OK only if every load works. Writes $B/venv_v2 (python), $B/venv_audit (pip-audit only), logs in $B/venv_v2_build/.
set -euo pipefail
B=/mnt/llmd/results/exps/aristides/release_check_20261123; REPO=${REPO:-$B/golden_src_v2}; O=$B/venv_v2_build; mkdir -p $O
cat > $O/build.sh <<EOS
set -x
nvidia-smi --query-gpu=name,driver_version --format=csv
rm -rf $B/venv_v2 $B/venv_audit
/home/toolkit/.conda/envs/pipeline-rl/bin/python3 -m venv $B/venv_v2 && $B/venv_v2/bin/pip install -q -U pip && $B/venv_v2/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cu126 -r $REPO/requirements.txt
$B/venv_v2/bin/pip freeze > $O/freeze.txt; $B/venv_v2/bin/pip --version
/home/toolkit/.conda/envs/pipeline-rl/bin/python3 -m venv $B/venv_audit && $B/venv_audit/bin/pip install -q -U pip pip-audit
$B/venv_audit/bin/pip-audit -r $O/freeze.txt --format json -o $O/audit.json; echo "audit exit \$?"
$B/venv_audit/bin/pip-audit -r $O/freeze.txt; true
cd $REPO && HF_HOME=/home/toolkit/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $B/venv_v2/bin/python - <<'PY' && echo SMOKE_OK || echo SMOKE_FAILED
import scoutroute, torch, numpy as np, pyarrow, datasets            # scoutroute first: it turns the Hub kernels off
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from scoutroute import jina
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), "numpy", np.__version__, "pyarrow", pyarrow.__version__)
m = jina.load().eval().cuda()
print("jina", np.asarray(m.encode(["def f(x): return x"], max_length=64, device="cuda")).shape)
n = "Qwen/Qwen3-4B-Instruct-2507"; tok = AutoTokenizer.from_pretrained(n)        # as extract.py loads it
q = AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map="auto", output_hidden_states=True).eval()
with torch.no_grad(): h = q(**tok(["hello"], return_tensors="pt").to(q.device)).hidden_states
print("qwen hidden states", len(h), tuple(h[-1].shape))
n = "Qwen/Qwen3-0.6B"; tok = AutoTokenizer.from_pretrained(n)                    # as finetune.py loads it
e = AutoModel.from_pretrained(n, dtype=torch.float32).cuda()
print("qwen06", tuple(e(**tok(["hello"], return_tensors="pt").to("cuda")).last_hidden_state.shape))
PY
EOS
make -C /home/toolkit/PipelineRL-SWE job JOB_NAME="rel_venv_v2" ENV=pipeline-rl CONDA_EXE=/opt/conda/bin/conda SNAPSHOT=0 GPU=1 GPU_MEM=40 CPU=16 CPU_MEM=64 \
  COMMAND="bash $O/build.sh > $O/build.log 2>&1; echo EXIT \$? >> $O/build.log" 2>&1 | grep -oE "QUEUING|RUNNING|[Ee]rror.*" | head -1
