"""Model Performance Tracking (Post-Deployment) — M5.

Sends a small batch of images with KNOWN true labels to the running service,
collects predictions, and reports accuracy + a confusion matrix. In production
this is how you detect drift between training accuracy and live accuracy.

Usage:
    # Uses the synthetic data folders by default (they have known labels).
    python scripts/monitor_performance.py --url http://localhost:8000 --n 20
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import httpx


def collect(url, class_names, raw_dir, n_per_class):
    records = []
    for label in class_names:
        files = sorted(glob.glob(os.path.join(raw_dir, label, "*.jpg")))
        random.shuffle(files)
        for path in files[:n_per_class]:
            with open(path, "rb") as f:
                resp = httpx.post(
                    f"{url}/predict",
                    files={"file": (os.path.basename(path), f, "image/jpeg")},
                    timeout=30,
                )
            if resp.status_code == 200:
                pred = resp.json()["label"]
                records.append({"true": label, "pred": pred,
                                "correct": pred == label})
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--class-names", nargs="+", default=["cat", "dog"])
    ap.add_argument("--n", type=int, default=10, help="samples per class")
    ap.add_argument("--out", default="models/live_performance.json")
    args = ap.parse_args()

    records = collect(args.url, args.class_names, args.raw_dir, args.n)
    if not records:
        print("No predictions collected — is the service running and is data present?")
        return

    correct = sum(r["correct"] for r in records)
    acc = correct / len(records)

    # Confusion matrix
    idx = {c: i for i, c in enumerate(args.class_names)}
    cm = [[0] * len(args.class_names) for _ in args.class_names]
    for r in records:
        cm[idx[r["true"]]][idx[r["pred"]]] += 1

    report = {
        "n_samples": len(records),
        "live_accuracy": round(acc, 4),
        "confusion_matrix": cm,
        "class_names": args.class_names,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
