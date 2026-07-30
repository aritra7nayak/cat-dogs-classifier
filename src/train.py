"""Train the baseline CNN, track everything in MLflow, save artifacts.

Logs to MLflow: parameters, per-epoch train/val loss & accuracy, final test
metrics, a confusion-matrix image and a loss-curve image, plus the model.
Saves models/model.pt (state_dict) and models/metadata.json for serving.

Usage:
    python -m src.train                 # uses params.yaml
    python -m src.train --epochs 3      # override any param
"""
from __future__ import annotations

import argparse
import json
import os

# Keep the classic file-based tracking store (./mlruns) usable with `mlflow ui`.
# MLflow 3.x gates it behind this flag; setting it keeps zero-config local tracking.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml

import mlflow

from src.dataset import make_dataloaders
from src.model import build_model


def load_config(path: str = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            total += x.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc, all_labels, all_preds


def confusion_matrix(labels, preds, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


def save_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_loss_curve(history, out_path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    a1.plot(history["train_loss"], label="train")
    a1.plot(history["val_loss"], label="val")
    a1.set_title("Loss"); a1.set_xlabel("epoch"); a1.legend()
    a2.plot(history["train_acc"], label="train")
    a2.plot(history["val_acc"], label="val")
    a2.set_title("Accuracy"); a2.set_xlabel("epoch"); a2.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=cfg["train"]["epochs"])
    p.add_argument("--batch-size", type=int, default=cfg["train"]["batch_size"])
    p.add_argument("--lr", type=float, default=cfg["train"]["learning_rate"])
    args = p.parse_args()
    cfg["train"]["epochs"] = args.epochs
    cfg["train"]["batch_size"] = args.batch_size
    cfg["train"]["learning_rate"] = args.lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dl, val_dl, test_dl, class_names = make_dataloaders(cfg)
    model = build_model(len(class_names), cfg["data"]["image_size"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg["train"]["learning_rate"])

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    with mlflow.start_run() as run:
        mlflow.log_params({
            "model": cfg["train"]["model"],
            "epochs": cfg["train"]["epochs"],
            "batch_size": cfg["train"]["batch_size"],
            "learning_rate": cfg["train"]["learning_rate"],
            "image_size": cfg["data"]["image_size"],
            "augment": cfg["train"]["augment"],
        })

        for epoch in range(cfg["train"]["epochs"]):
            model.train()
            run_loss, correct, total = 0.0, 0, 0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                run_loss += loss.item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += x.size(0)
            tr_loss = run_loss / max(total, 1)
            tr_acc = correct / max(total, 1)
            val_loss, val_acc, _, _ = evaluate(model, val_dl, criterion, device)

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(val_acc)

            mlflow.log_metrics({
                "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": val_loss, "val_acc": val_acc,
            }, step=epoch)
            print(f"epoch {epoch+1}/{cfg['train']['epochs']} "
                  f"train_loss={tr_loss:.4f} val_acc={val_acc:.4f}")

        # Final test evaluation
        test_loss, test_acc, y_true, y_pred = evaluate(
            model, test_dl, criterion, device)
        mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc})
        print(f"TEST acc={test_acc:.4f} loss={test_loss:.4f}")

        os.makedirs("models", exist_ok=True)
        cm = confusion_matrix(y_true, y_pred, len(class_names))
        save_confusion_matrix(cm, class_names, "models/confusion_matrix.png")
        save_loss_curve(history, "models/loss_curve.png")
        mlflow.log_artifact("models/confusion_matrix.png")
        mlflow.log_artifact("models/loss_curve.png")

        # Save serving artifacts
        model_path = cfg["output"]["model_path"]
        meta_path = cfg["output"]["metadata_path"]
        torch.save(model.state_dict(), model_path)
        metadata = {
            "class_names": class_names,
            "image_size": cfg["data"]["image_size"],
            "model_type": "SimpleCNN",
            "test_accuracy": test_acc,
            "mlflow_run_id": run.info.run_id,
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(meta_path)
        print(f"Saved model -> {model_path}")
        print(f"Saved metadata -> {meta_path}")
        print(f"MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
