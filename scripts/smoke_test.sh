#!/usr/bin/env bash
# Post-deploy smoke test (M4): call /health and one /predict.
# Exits non-zero if either fails, so the CD pipeline fails on a bad deploy.
set -euo pipefail

URL="${1:-http://localhost:8000}"
echo "Smoke test against: $URL"

# 1) Health check ------------------------------------------------------------
echo "[1/2] Health check..."
HEALTH=$(curl -fsS "$URL/health")
echo "  -> $HEALTH"
echo "$HEALTH" | grep -q '"status":"ok"' || { echo "Health check FAILED"; exit 1; }

# 2) Prediction check --------------------------------------------------------
echo "[2/2] Prediction check..."
# Generate a tiny test image on the fly (1x1 red pixel is enough to exercise the path).
python3 - <<'PY'
from PIL import Image
Image.new("RGB", (224, 224), (200, 140, 90)).save("/tmp/smoke.jpg")
PY
PRED=$(curl -fsS -F "file=@/tmp/smoke.jpg;type=image/jpeg" "$URL/predict")
echo "  -> $PRED"
echo "$PRED" | grep -q '"label"' || { echo "Prediction FAILED"; exit 1; }

echo "SMOKE TEST PASSED"
