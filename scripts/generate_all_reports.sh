#!/usr/bin/env bash
# One entered date, individual index dates, sequential model calls and checkpoints.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash scripts/generate_all_reports.sh YYYY-MM-DD [START_PATIENT=1] [END_PATIENT=62] [extra batch options]'
    exit 2
fi
ENTERED_DATE=$1
START_PATIENT=${2:-1}
END_PATIENT=${3:-62}
if (( $# > 3 )); then
    shift 3
else
    set --
fi
export PYTHONUNBUFFERED=1
python -u batch_clinical_reports.py --entered-date "$ENTERED_DATE" --start-patient "$START_PATIENT" --end-patient "$END_PATIENT" "$@"
