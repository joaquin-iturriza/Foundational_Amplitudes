#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --gres=gpu:1
# Ten-second infrastructure check: env activates, GPU visible. Not a training run.
# The limit is 10 min, not 3: a cold node on CC-IN2P3 takes ~2.5 min to import torch from /sps.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
echo "site=$CCORCH_SITE host=$(hostname) project=$PROJECT_DIR data=$DATA_DIR"
# node-local space (a full /dev/shm kills every DataLoader at SemLock: ccwgslurm0106, 2026-12-03) and who holds it
df -h /dev/shm /tmp 2>&1; ls -l /dev/shm 2>/dev/null | awk 'NR>1{n[$3]++; b[$3]+=$5} END{for(u in n) print "shm", u, n[u], "files", b[u], "bytes"}'
python -c "import sys,torch;print(f\"python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}\")"
# the attention kernel the model uses (xformers, CUDA only): a GPU it has no kernels for fails here, not in a trial
# RUN_DONE (projects.toml end_markers) only when it passed: printing it holds this script to it (marker_producers);
# pipefail and the last 20 lines keep a failure's exit status and Traceback
set -o pipefail
python -c "import torch,xformers,xformers.ops as xo;q=torch.randn(1,64,8,16,device='cuda');print('xformers',xformers.__version__,'attention ok',tuple(xo.memory_efficient_attention(q,q,q).shape))" 2>&1 | tail -n 20 && echo RUN_DONE
