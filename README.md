# BaBank – Customer Churn Prediction and Segmentation

## 1. Overview

BaBank is a Business Analytics project that predicts customer churn, identifies customer segments, and supports targeted retention decisions using original customer data and synthetic banking behavior.

**Workflow:** Data Generation → EDA & Cleaning → Feature Engineering → Classification & Segmentation → Deployment → Retention & Monitoring.

### Live Demo

- [Dashboard](https://babank-dashboard.onrender.com/)
- [API Documentation](https://babank.onrender.com/docs)
- [Monitoring Dashboard](https://babank-dashboard.onrender.com/monitoring)
- [Final Report](report/main.pdf)

## 2. Project Structure

- `notebooks/`, `data/`: data generation, EDA and cleaning
- `preprocessing/`, `models/`, `config/`, `segmentation/`: research pipeline
- `results/`, `clustering_research/`: experiment results
- `model_development/`, `api/`, `frontend/`: serving
- `demo_data/`, `monitoring/`: monitoring
- `report/`: report and LaTeX source

## 3. Installation

Requirements: Python 3.12 (research), Python 3.11 (serving), Git and Node.js 22.12+ (or 24, for the frontend).

Run the following commands in Windows PowerShell:

```powershell
git clone https://github.com/maythepd/intro-to-ba.git
cd intro-to-ba
py -3.12 -m venv .venv-research
$research = ".\.venv-research\Scripts\python.exe"
& $research -m pip install -r requirements.txt
```

Run all commands from the repository root. If you open a new PowerShell window, set `$research` again. On macOS/Linux, use `.venv-research/bin/python` instead of `& $research` (and `python3.12 -m venv` to create the environment).

Use separate environments for research and serving. The research model and numerical-library versions are pinned; fresh training can still differ across platforms. Set the research thread limits before running experiments:

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

On Linux/macOS use `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.

## 4. Dataset Preparation

Download and validate the exact dataset used for the study (Kaggle version 3):

```powershell
& $research -m tools.prepare_demo_source
```

Alternatively, download [Kaggle version 3](https://www.kaggle.com/datasets/maythepd/full-dataset-intro2ba/versions/3) manually and extract these files into:

```text
data/full_dataset/
├── kaggle_bank_churn.csv
├── accounts.csv
├── login.csv
├── transactions.csv
├── savings_cycles.csv
├── complaints.csv
├── customer_context.csv
└── generation_manifest.json
```

The download command requires an empty destination. Skip it if the complete version 3 dataset is already in place.

See the [Data Dictionary](synth_data_dict.md) for field definitions and business rules.

## 5. Analytical Pipeline

Run all commands from the repository root.

### 5.1. Data Generation, EDA and Cleaning

Start Jupyter from the research environment:

```powershell
& $research -m notebook
```

Open and run the following notebooks:

| Notebook | Purpose |
|---|---|
| `notebooks/synthetic_bank_data.ipynb` | Generate synthetic banking data using seed 42 |
| `notebooks/eda.ipynb` | Exploratory analysis, data validation and cleaning |

Data generation is optional if the complete dataset has already been downloaded. Regeneration overwrites the synthetic CSV files. For byte-level regeneration, use Python 3.12 with NumPy 2.3.5 and pandas 2.2.3 in a separate notebook environment; do not install the optional Faker package. Keep the downloaded version 3 files for reproducing the serving checkpoint.

EDA and cleaning results are saved in `results/eda_cleaning/`.

### 5.2. Feature Engineering and Classification

First verify the saved research checkpoints on the reconstructed test set:

```powershell
& $research -m tools.verify_report
```

This verifies the three tuned models, default LR/RF metrics, and LR/RF threshold sweeps against the report. The final default XGBoost checkpoint is unavailable. Fresh training can differ numerically from the reported results.

To retrain the default 253-feature models at threshold 0.35 and export a new threshold sweep:

```powershell
& $research main.py --mode compare
```

Feature ablation uses the 24 configurations in the report for each model.

```powershell
foreach ($model in @("lr", "rf", "xgboost")) {
    & $research main.py --mode ablation --model-type $model --output-dir "results/reproduced/ablation/$model"
}
& $research -m tools.collect_ablation
```

Optuna uses the selected feature configuration for each model, 30 trials and 10 folds.

```powershell
& $research main.py --mode tune --model-type lr --study-config "+ Quant + Fisher LDA" --n-trials 30 --cv-folds 10 --output-dir results/reproduced/tuning/lr
& $research main.py --mode tune --model-type rf --study-config "Raw Kaggle Only (10 Base)" --n-trials 30 --cv-folds 10 --output-dir results/reproduced/tuning/rf
& $research main.py --mode tune --model-type xgboost --study-config "Post-ETL Base (No Domain/Psych/Geom)" --n-trials 30 --cv-folds 10 --output-dir results/reproduced/tuning/xgboost
```

For a quick check, use `--n-trials 1 --cv-folds 2` or select individual cases with `--ablation-case`. Full experiments, especially temporal and graph embeddings, take longer.

```powershell
& $research main.py --mode compare --rebuild-dataset --output-dir results/reproduced/rebuild
```

The rebuild overwrites `data/full_bank_data.csv`. New runs write to `results/reproduced/`.

### 5.3. Customer Segmentation

K-Means A–D validation scores and the selected Ward four-cluster results reproduce the report at its stated precision.

```powershell
& $research main.py --mode segmentation
& $research main.py --mode hierarchical --config config/hierarchical_final.yaml --output-dir results/reproduced/hierarchical/final
& $research main.py --mode hierarchical --config config/hierarchical_standard_ablation.yaml --output-dir results/reproduced/hierarchical/standard
& $research main.py --mode hierarchical --config config/hierarchical_robust_ablation.yaml --output-dir results/reproduced/hierarchical/robust
```

## 6. Application Deployment

The application is deployed on Render and can be accessed through the live demo links above.

To run it locally, use a separate Python environment and the original version 3 data:

```powershell
py -3.11 -m venv .venv-serving
$serving = ".\.venv-serving\Scripts\python.exe"
& $serving -m pip install -r requirements-serving.txt

& $serving -m api.prepare_module5 --source data/full_dataset
& $serving -m api.official_data --source data/full_dataset
& $serving -m api.segmentation_service

Copy-Item frontend/.env.example frontend/.env
& $serving api.py serve
```

The launcher installs frontend dependencies if needed. On macOS/Linux, use `.venv-serving/bin/python` instead of `& $serving` and `cp frontend/.env.example frontend/.env`.

- Local dashboard: http://localhost:5173
- Local API: http://localhost:8000/docs

The application uses the frozen XGBoost checkpoint and preprocessing in `model_development/` and separately fitted K-Means and Ward segmentation models. LR and RF are monitoring challengers; research results are separate from the live serving model.

Deployment settings are defined in `render.yaml`.

## 7. Model Monitoring

After preparing the serving artifacts, stop the local server (Ctrl+C). Use the same serving environment and a local SQLite database; PostgreSQL is not required.

```powershell
$serving = ".\.venv-serving\Scripts\python.exe"
$env:DATABASE_URL = "sqlite:///artifacts/monitoring/local.sqlite3"
$env:DEMO_DATA_DIR = "data/demo"
$env:ENABLE_MONITORING_DEMO = "true"

& $serving -m monitoring.migrate
& $serving -m api.prepare_challengers --verify-study
& $serving -m demo_data.generate --multiplier 10 --max-samples 10000 --seed 42
& $serving -m demo_data.validate
& $serving -m demo_data.labels --seed 4242
& $serving -m monitoring.multi_model_replay --all --labels data/demo/synthetic_outcomes.csv --export-dir artifacts/five-model-results

& $serving api.py serve
```

On macOS/Linux, set the same environment variables with `export NAME=value` instead of `$env:NAME`.

Use the research Jupyter environment to run `notebooks/module7_monitoring.ipynb` after replay export.

The monitoring dashboard compares three classifiers and two clustering models across five simulated batches.

Simulated monitoring results do not establish real-world model performance.

## 8. Report and Results

- [Final Report](report/main.pdf)
- [Data Dictionary](synth_data_dict.md)
- [EDA and Cleaning Results](results/eda_cleaning/)
- [Classification Results](results/)
- [Optuna Results](results/best_configs_optuna/)
- [Reproduction Check](results/reproducibility/)
- [K-Means Experiments](docs/segmentation.md)
- [Hierarchical Clustering Method](docs/hierarchical_clustering.md)
- [Historical Ward Results](clustering_research/hierarchical/)

To compile the report locally (a TeX installation with Vietnamese T5 font support is required):

```bash
cd report
latexmk -pdf main.tex
```

Alternatively, upload the contents of `report/` to Overleaf and compile `main.tex` using pdfLaTeX.
