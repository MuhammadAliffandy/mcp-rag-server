#!/usr/bin/env bash
# Do not spend another batch on a model service that cannot complete a synthetic request.
set -euo pipefail
export PYTHONUNBUFFERED=1
python -u check_report_service.py --recover --output-dir clinical_reports
exec bash scripts/generate_all_reports.sh 2026-02-11 1 62 --output-dir clinical_reports --retry-failed
