#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
: "${REGISTRATION_CONFIG:?Set REGISTRATION_CONFIG to a registration YAML file}"
: "${REGISTRATION_QC_CONFIG:?Set REGISTRATION_QC_CONFIG to a registration QC YAML file}"

"${PYTHON}" "${SCRIPT_DIR}/src/register_pair.py" --config "${REGISTRATION_CONFIG}"
"${PYTHON}" "${SCRIPT_DIR}/src/qc_registration.py" --config "${REGISTRATION_QC_CONFIG}"
