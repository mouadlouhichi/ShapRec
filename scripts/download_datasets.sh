#!/usr/bin/env bash
# Helper to trigger dataset downloads/preprocessing via the Python loaders.
# This keeps data handling consistent with the codebase and avoids ad‑hoc wget calls.

set -e

echo "Preparing MovieLens 1M..."
python - <<'PY'
from data import load_dataset
from config import config
load_dataset("ml-1m", str(config.DATA_DIR), test_ratio=0.1)
print("MovieLens ready at", config.DATA_DIR)
PY

echo "Preparing Amazon Books (5-core subset)..."
python - <<'PY'
from data import load_dataset
from config import config
try:
    load_dataset("amazon-books", str(config.DATA_DIR), test_ratio=0.1, max_interactions=200000)
    print("Amazon Books ready.")
except Exception as e:
    print("Amazon download may require manual step; skipping. Error:", e)
PY

echo "Done."
