#!/bin/bash
# CropScape's CDL for 2022-2023 (after mpc.MPC_CDL_LAST) for every state in $STATES, once,
# into data/cdl (link it to $SCRATCH/qdann/cdl first: read.sbatch's header). mpc.cropscape
# skips a file already there and never leaves a partial one under the final name, so a
# rerun or a requeue fetches only what is missing. A state that fails doesn't stop the
# others, but fails the job, so a read chain on afterok waits for a rerun.
#   [ "$(readlink data/cdl)" = "$SCRATCH/qdann/cdl" ] && \
#     STATES=data/us/maize/states.txt sbatch --parsable sherlock/cdl.sbatch
#
#SBATCH --job-name=qdann-cdl
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/cdl_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${STATES:?}"
[ -s "$STATES" ] || { echo "no $STATES"; exit 1; }
# the container trusts no CA beyond its own; CropScape's chain needs the host's bundle
apptainer exec --bind /etc/pki:/etc/pki --env SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt \
    py.sif .venv/bin/python - "$STATES" <<'EOF'
import sys
from qdann import mpc

failed = []
for state in open(sys.argv[1]).read().split():
    for year in (2022, 2023):
        try:
            print(mpc.cropscape(year, state), flush=True)
        except Exception as error:
            print(f"FAILED {year} {state}: {error!r}", flush=True)
            failed.append((year, state))
sys.exit(f"{len(failed)} failed: {failed}" if failed else 0)
EOF
