# Cats vs Dogs — End-to-End MLOps Pipeline

Binary image classification (cat vs dog) built as a full MLOps pipeline:
model development + experiment tracking, packaging into a REST API,
containerization, CI, CD with a smoke-test gate, and monitoring.

## Start here
Follow **TODO.md** — a complete, step-by-step Windows (PowerShell) guide that takes
you from setup to a deployed, monitored service.

## Module map
| Module | Focus | Where |
|--------|-------|-------|
| M1 | Model dev, MLflow tracking, Git + DVC versioning | `src/`, `params.yaml`, `dvc.yaml` |
| M2 | FastAPI service + Docker container | `app/`, `docker/`, `requirements.txt` |
| M3 | Unit tests + CI (build, test, push image) | `tests/`, `.github/workflows/ci.yml` |
| M4 | CD + deployment + smoke test | `docker-compose.yml`, `k8s/`, `.github/workflows/cd.yml` |
| M5 | Logging, Prometheus metrics, performance tracking | `app/main.py`, `scripts/monitor_performance.py` |

## Structure
```
src/                 preprocessing, dataset, CNN model, training (MLflow), inference
app/main.py          FastAPI service: /health /predict /metrics /stats
tests/               pytest unit tests (preprocessing + inference)
docker/Dockerfile    container image
docker-compose.yml   single-node deploy target
k8s/                 Kubernetes Deployment + Service
.github/workflows/   ci.yml (test/build/push) + cd.yml (deploy/smoke)
scripts/             smoke test, prediction client, performance monitor, Kaggle prep
models/              trained model.pt, metadata.json, plots, architecture diagram
params.yaml          central config     dvc.yaml   DVC training pipeline
```

## Dataset
Place images as `data/raw/cat/*.jpg` and `data/raw/dog/*.jpg` (see `data/README.md`),
then version with DVC. Images are resized to 224×224 RGB and split 80/10/10.
