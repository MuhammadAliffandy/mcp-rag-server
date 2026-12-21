#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
exec python -u private_ollama_reports.py --gpu 3 "$@"
