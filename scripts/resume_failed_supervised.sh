#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
exec python -u resume_failed_reports.py "$@"
