#!/usr/bin/env bash
# Reproduce every artefact from a fresh clone. Run from the repository root inside the virtual environment.
set -euo pipefail
export PYTHONPATH=.
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
python scripts/partD_build_index.py
python scripts/partD_support_assistant.py
python scripts/partC_customer_intelligence.py
python scripts/partE_serving_and_responsible_ai.py
python tests/api_checks.py
python mlops/pipeline_gates.py
