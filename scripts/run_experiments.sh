#!/usr/bin/env bash
# Run the full suite of experiments used in the paper.

set -e
EXPERIMENT=${1:-all}

python -m experiments.run_all --experiment "$EXPERIMENT" --device "${DEVICE:-cuda}" --output_dir "${OUTPUT_DIR:-results}"
