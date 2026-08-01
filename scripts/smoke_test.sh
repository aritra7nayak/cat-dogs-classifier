#!/usr/bin/env bash
# Post-deploy smoke test (M4): call /health and one /predict.
# Exits non-zero if either fails, so the CD pipeline fails on a bad deploy.
# Uses an embedded base64 JPEG so it needs NO Python/PIL on the runner.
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
# A tiny valid 32x32 JPEG, embedded so we don't depend on PIL/Python here.
SMOKE_B64='/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAAgACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDoKKKK+XPpwooooAKKKKACiiigD//Z'
echo "$SMOKE_B64" | base64 -d > /tmp/smoke.jpg
PRED=$(curl -fsS -F "file=@/tmp/smoke.jpg;type=image/jpeg" "$URL/predict")
echo "  -> $PRED"
echo "$PRED" | grep -q '"label"' || { echo "Prediction FAILED"; exit 1; }

echo "SMOKE TEST PASSED"
