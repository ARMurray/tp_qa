#!/bin/bash
#SBATCH --job-name=corr_export_icis
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --partition=compute
#SBATCH --account=grdvuln
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/work/GRDVULN/tp_qa/correction/logs/export_icis_%A.log

# Stage 1 scores for every ICIS-NPDES location linked to a CWNS plant, for the ECHO
# team's QA dashboard. Reads 01f's seed sites, 05's stage1_sites and 13's output.
#
#   sbatch export_icis_scores.slurm
#
# Writes correction/diagnostics/exports/icis_location_scores_<date>.csv (one row per NPDES permit) and its
# data dictionary. The job pushes them with its log when it ends.

source /work/GRDVULN/tp_qa/correction/scripts/_common.sh

python "$SCRIPTS/export_icis_scores.py"
RC=$?
echo "Finished: $(date)  (exit $RC)"
exit $RC
