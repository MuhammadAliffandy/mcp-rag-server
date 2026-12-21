#!/usr/bin/env bash
# Use one bounded native Ollama profile for readiness and report requests.
set -euo pipefail
export PYTHONUNBUFFERED=1
python -u check_report_service.py --native-ollama --recover --output-dir clinical_reports
exec bash scripts/generate_all_reports.sh 2026-02-11 1 62 --output-dir clinical_reports --retry-failed --native-ollama
