#!/usr/bin/env bash
# All patients share an explicit entered date; their index dates are selected separately.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash scripts/generate_all_reports.sh YYYY-MM-DD [START_PATIENT=1] [END_PATIENT=62]'
    exit 2
fi
ENTERED_DATE=$1
START_PATIENT=${2:-1}
END_PATIENT=${3:-62}
export PYTHONUNBUFFERED=1
for ((patient=START_PATIENT; patient<=END_PATIENT; patient++)); do
    python -u clinical_report.py --patient-id "$patient" --entered-date "$ENTERED_DATE" --resume
done
