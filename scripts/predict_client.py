"""Simple client to test the running inference service.

Usage:
    python scripts/predict_client.py path/to/image.jpg
    python scripts/predict_client.py path/to/image.jpg --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import sys

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--url", default="http://localhost:8000")
    args = ap.parse_args()

    # Health check first
    h = httpx.get(f"{args.url}/health", timeout=10)
    print("HEALTH:", h.json())

    with open(args.image, "rb") as f:
        files = {"file": (args.image, f, "image/jpeg")}
        r = httpx.post(f"{args.url}/predict", files=files, timeout=30)
    if r.status_code != 200:
        print("ERROR", r.status_code, r.text)
        sys.exit(1)
    print("PREDICTION:", r.json())


if __name__ == "__main__":
    main()
