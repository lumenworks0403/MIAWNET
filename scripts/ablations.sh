#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m miawnet.train --config configs/ablations/baseline.yaml "$@"
python -m miawnet.train --config configs/ablations/mfie.yaml "$@"
python -m miawnet.train --config configs/ablations/afw.yaml "$@"
python -m miawnet.train --config configs/droneris.yaml --output runs/ablations/full "$@"
