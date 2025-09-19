# CA Housing Project (Skeleton)

This repository follows a clean ML project structure for EDA → preprocessing → training → evaluation.

## Structure
- `data/raw/` : raw datasets
- `data/train/` : processed training sets
- `data/test/` : processed test sets
- `images/` : generated plots and figures
- `models/` : saved model artifacts (e.g., .pkl)
- `analysis/` : notebooks (EDA, training)

## How to use
1. Run `analysis/eda.ipynb` to explore data and save processed features to `data/train/`.
2. Implement preprocessing in `preprocessing_pipeline.py` and use it in `analysis/training.ipynb`.
3. Save trained models to `models/` and figures to `images/`.
