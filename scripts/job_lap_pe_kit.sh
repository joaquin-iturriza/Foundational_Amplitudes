#!/bin/bash
#SBATCH --job-name=lap_pe_kit
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
# kit_benchmark: every graph of one KIT sidecar (tools/kit_hardps.DIAGRAMS_OF; argument or KIT_LAP_PROC, default ee_uug, the
# one kit_ee_uug__me2 reads; ee_ttbar_nlo for kit_ee_tt__virt_finite) on a CC V100 node, to $DATA_DIR/lap_pe/kit_hardps_v100.npz
# (ee_uug) or kit_hardps_<proc>_v100.npz (rebuild_run.legacy_lap_pe loads every kit_hardps*_v100.npz beside catalog_v4_v100.npz). First the
# node is checked against the stored V100 table (--check) and against catalog_v4_v100.npz on the graphs both hold (--compare).
#     site submit ccin2p3 FA scripts/job_lap_pe_kit.sh --interactive --item kit_benchmark [-- <proc>]
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -o pipefail
# LAP_PE_KIT_CPUCHECK=1: a CPU dry run of this script (writes to $SCRATCH, skips the V100 --check which a CPU node cannot pass)
PROC="${1:-${KIT_LAP_PROC:-ee_uug}}"
OUT="$DATA_DIR/lap_pe/kit_hardps_v100.npz"
[ "$PROC" = ee_uug ] || OUT="$DATA_DIR/lap_pe/kit_hardps_${PROC}_v100.npz"
[ -z "$LAP_PE_KIT_CPUCHECK" ] || OUT="$SCRATCH/zz_lap_pe_cpucheck_${SLURM_JOB_ID:-$$}.npz"
[ ! -e "$OUT" ] || { echo "REFUSED: $OUT exists"; exit 1; }
T="$SCRATCH/zz_lap_pe_kit_${SLURM_JOB_ID:-$$}.npz"
python evaluate_daniels_catalog/lap_pe_table.py --sidecars data/diagrams --only "$PROC" --all --report "$PROC" \
    --check evaluate_daniels_catalog/model/lap_pe.json --out "$T" | tee "$T.log" || exit 1
[ -n "$LAP_PE_KIT_CPUCHECK" ] || grep -q "LAP_PE_CHECK .* 0 not reproduced" "$T.log" || { echo "CHECK_FAILED: this node does not reproduce the stored V100 table"; exit 1; }
python evaluate_daniels_catalog/lap_pe_table.py --sidecars data/diagrams --report "$PROC" --compare "$DATA_DIR/lap_pe/catalog_v4_v100.npz" "$T" | tee -a "$T.log"
mv "$T" "$OUT" && echo "LAP_PE_KIT_DONE $OUT"
