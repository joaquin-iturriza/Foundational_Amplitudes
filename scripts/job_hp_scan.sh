#!/bin/bash
#SBATCH --job-name=hp_scan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=hp_scan_%j.out
#SBATCH --error=hp_scan_%j.out
# CPU only, read-only: analysis/hp_defaults/site_scan.py over this site's sweep dirs (plan entry hp_defaults); its
# stdout (HPSCAN chunks) is read back from the job log by `site logs`.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
python analysis/hp_defaults/site_scan.py
echo "hp_scan done"
