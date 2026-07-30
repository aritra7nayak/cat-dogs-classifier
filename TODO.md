# TODO (Windows / PowerShell) — Cats vs Dogs MLOps

Follow this file top to bottom in **Windows PowerShell** (not CMD — some commands
differ). Your dataset is already in `data\raw\cat` and `data\raw\dog`, so the
Kaggle download steps are skipped.

> You submit TWO things: this project as a ZIP, and a screen recording. No report
> is required (the .docx report is a bonus if you want it).

---

## STEP 0 — Install once
- Python 3.12, Git, Docker Desktop, and a GitHub account.
- (Optional, Step 13 only) minikube + kubectl.

Verify in PowerShell:
```powershell
python --version
git --version
docker --version
```

---

## STEP 1 — Open project, create environment, install
```powershell
cd mlops-cats-dogs
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
git init
```
> If activation is blocked ("running scripts is disabled"), run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` then re-run the activate line.
> If Git asks who you are: `git config user.name "Your Name"` and
> `git config user.email "you@example.com"`.

---

## STEP 1b — Turn ON your GPU (important)
The default install is CPU-only. Check whether PyTorch sees your GPU:
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```
- If it prints **True** → you're done, skip to Step 2.
- If it prints **False** → install the CUDA build. Go to
  https://pytorch.org/get-started/locally/ , choose **Windows + Pip + your CUDA
  version**, and run the command it shows. It looks like this (CUDA 12.4 example):
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
  ```
  Then re-check:
  ```powershell
  python -c "import torch; print(torch.cuda.is_available())"
  ```
  It should now print **True**. Training then uses the GPU automatically.

---

## STEP 2 — Verify your data
```powershell
(Get-ChildItem data\raw\cat).Count
(Get-ChildItem data\raw\dog).Count
```
You should see your image counts for each class.
> Optional: to cap/balance the set, run
> `python scripts\prepare_kaggle_data.py --src data\raw --limit 3000`
> (not needed if you're happy with what you placed).

---

## STEP 3 — Version the dataset with DVC + first commit  (M1)
```powershell
dvc init
dvc add data\raw
git add -A
git commit -m "Initial commit: MLOps pipeline + DVC-tracked dataset"
```
This records the code in Git and the dataset via a small `data\raw.dvc` pointer
(the images themselves stay out of Git).

---

## STEP 4 — Train on your GPU  (M1)
```powershell
python -m src.train --epochs 15
```
- Uses your GPU automatically (from Step 1b). With the full dataset you can push
  epochs higher (e.g. `--epochs 20`) for better accuracy.
- Verify the outputs:
```powershell
Get-ChildItem models
# expect: model.pt  metadata.json  confusion_matrix.png  loss_curve.png
```
> If you hit a multiprocessing/pickle error on Windows, open `params.yaml` and set
> `num_workers: 0`, then re-run.

---

## STEP 5 — Check experiment tracking  (M1)
```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
mlflow ui --backend-store-uri ./mlruns
```
Open **http://localhost:5000** → open your run → confirm params, metrics, and the
confusion-matrix / loss-curve artifacts. Press **Ctrl+C** to stop the UI.

---

## STEP 6 — Run the unit tests  (M3)
```powershell
pytest -v
```

---

## STEP 7 — Run the API locally  (M2)
Open a SECOND PowerShell window for the test commands; leave the server in the first.

Window A (leave running):
```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Window B (find a real filename, then test):
```powershell
curl.exe http://localhost:8000/health
$img = "data\raw\dog\" + (Get-ChildItem data\raw\dog | Select-Object -First 1).Name
curl.exe -F "file=@$img;type=image/jpeg" http://localhost:8000/predict
```
> Use `curl.exe` (with the .exe). Plain `curl` in PowerShell is a different command
> and won't work for the upload. Stop the server with **Ctrl+C** before Step 8.

---

## STEP 8 — Build & run the Docker container  (M2)
```powershell
docker build -f docker/Dockerfile -t cats-dogs:latest .
docker run --rm -p 8000:8000 cats-dogs:latest
```
In another window:
```powershell
curl.exe http://localhost:8000/health
```
Stop the container with **Ctrl+C**.

---

## STEP 9 — Deploy with Docker Compose + smoke check  (M4)
```powershell
docker compose up --build -d
curl.exe http://localhost:8000/health
# smoke check (PowerShell version of the pipeline's smoke test):
$img = "data\raw\cat\" + (Get-ChildItem data\raw\cat | Select-Object -First 1).Name
curl.exe -F "file=@$img;type=image/jpeg" http://localhost:8000/predict
docker compose down
```
> `scripts\smoke_test.sh` is the Bash script the CD pipeline runs on GitHub's Linux
> runners — you don't need to run it locally on Windows.

---

## STEP 10 — Push to GitHub  (M1 — code versioning)
```powershell
# create an EMPTY repo on github.com first (no README), then:
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```
Then on GitHub: **Settings → Actions → General → Workflow permissions →**
select **"Read and write permissions" → Save**.

---

## STEP 11 — Watch CI run  (M3)
GitHub → **Actions** tab → "CI - Test, Build & Publish Image" runs on your push
(tests → build image → push to GHCR). Wait for the green check.

## STEP 12 — Watch CD run + smoke test  (M4)
After CI passes, "CD - Deploy & Smoke Test" runs automatically (pull → deploy →
smoke test). Confirm it's green. (Step 9 already showed the same deploy locally.)

---

## STEP 13 — (OPTIONAL) Kubernetes  (M4 alternative)
```powershell
minikube start
minikube image load cats-dogs:latest
kubectl apply -f k8s\deployment.yaml
kubectl apply -f k8s\service.yaml
kubectl get pods
minikube service cats-dogs --url
```

---

## STEP 14 — Monitoring & logs  (M5)
With the service running (Step 7, 8, or 9), in another window:
```powershell
curl.exe http://localhost:8000/stats
curl.exe -s http://localhost:8000/metrics | Select-Object -First 15
python scripts\monitor_performance.py --url http://localhost:8000 --n 20
Get-Content models\live_performance.json
```
The server window also prints one log line per prediction (label, confidence, latency).

---

## STEP 15 — Package for submission (PowerShell)
This makes a clean ZIP without the huge `.venv` and raw images (your trained model
is included; the dataset is DVC-tracked):
```powershell
cd ..
$tmp = "mlops-cats-dogs-submit"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
Copy-Item mlops-cats-dogs $tmp -Recurse
Remove-Item -Recurse -Force "$tmp\.venv","$tmp\data\raw" -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Force $tmp -Include "__pycache__" -Directory | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Compress-Archive -Path $tmp -DestinationPath mlops-cats-dogs.zip -Force
Remove-Item -Recurse -Force $tmp
```
Submit **mlops-cats-dogs.zip** (plus your screen recording).
> This keeps `mlruns\` (your MLflow experiment history) and `.git\` as evidence of
> tracking and versioning.

---

## Quick fixes
- **`torch.cuda.is_available()` is False** → redo Step 1b with the CUDA build from
  pytorch.org.
- **Activate.ps1 blocked** → `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **`curl` behaves oddly** → use `curl.exe` (Step 7).
- **DataLoader error while training** → set `num_workers: 0` in `params.yaml`.
- **`mlflow ui` file-store error** → run the `$env:MLFLOW_ALLOW_FILE_STORE="true"`
  line first (Step 5).
- **Port 8000 in use** → run uvicorn/compose on `--port 8001` and curl that port.

## Which step proves which module
- M1: Steps 3, 4, 5, 10   |   M2: Steps 7, 8   |   M3: Steps 6, 11
- M4: Steps 9, 12, 13     |   M5: Step 14
