# Dataset

Place your Kaggle Cats vs Dogs images here:

```
data\raw\cat\   -> all cat images (*.jpg)
data\raw\dog\   -> all dog images (*.jpg)
```

Images can be any size; the pipeline resizes them to 224x224 RGB and splits
80/10/10 (train/val/test) using the seed in params.yaml.

Version the dataset with DVC (see TODO.md, Step 3):
```powershell
dvc add data\raw
```
The images stay out of Git; a small data\raw.dvc pointer is committed instead.
