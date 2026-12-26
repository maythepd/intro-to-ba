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

| Directory | Description |
|---|---|
| `data/` | Datasets |
| `notebooks/` | Synthetic data generation, EDA and cleaning |
| `preprocessing/` | Data processing and feature engineering |
| `models/` | Classification models |
| `segmentation/` | K-Means clustering |
| `clustering_research/hierarchical/` | Archived Ward experiment results and fitted artifacts |
| `model_development/` | Earlier classification experiments and serving checkpoints |
| `config/` | Pipeline and model configurations |
| `api/` | FastAPI backend |
| `frontend/` | React dashboard |
| `demo_data/` | Synthetic monitoring data |
| `monitoring/` | Model performance and data drift monitoring |
| `results/` | Experiment results |
| `report/` | Final report and LaTeX source |

## 3. Installation

Requirements: Python 3.11, Git and Node.js 22.12+ (or 24, for the frontend).

Run the following commands in Windows PowerShell:

```powershell
git clone https://github.com/maythepd/intro-to-ba.git
cd intro-to-ba
py -3.11 -m venv .venv-research
$research = ".\.venv-research\Scripts\python.exe"
& $research -m pip install -r requirements.txt jupyter
```

Run all commands from the repository root. If you open a new PowerShell window, set `$research` again. On macOS/Linux, use `.venv-research/bin/python` instead of `& $research` (and `python3.11 -m venv` to create the environment).

Use separate environments for research and serving, as their scikit-learn versions differ.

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

Data generation is optional if the complete dataset has already been downloaded. Regeneration overwrites the synthetic CSV files. For the original generation configuration, do not install the optional Faker package. Keep the downloaded version 3 files for reproducing the serving checkpoint.

EDA and cleaning results are saved in `results/eda_cleaning/`.

### 5.2. Feature Engineering and Classification

Preprocessing, data splitting and feature engineering are integrated into the classification pipeline.

```powershell
# Model comparison
& $research main.py --mode compare

# Individual models
& $research main.py --mode train --model-type lr
& $research main.py --mode train --model-type rf
& $research main.py --mode train --model-type xgboost

# Feature ablation and hyperparameter tuning
& $research main.py --mode ablation --model-type xgboost
& $research main.py --mode tune --model-type xgboost
```

For a quick tuning check, add `--n-trials 1 --cv-folds 2`. Full ablation and tuning may take longer.

Pipeline settings are defined in `config/config.yaml`.

To rebuild the aggregated dataset from the raw tables instead of using the supplied `data/full_bank_data.csv`, run:

```powershell
& $research main.py --mode compare --rebuild-dataset
```

### 5.3. Customer Segmentation

```powershell
# K-Means
& $research main.py --mode segmentation

# Hierarchical clustering
& $research main.py --mode hierarchical --config config/hierarchical_final.yaml

# Ward sensitivity experiments
& $research main.py --mode hierarchical --config config/hierarchical_standard_ablation.yaml
& $research main.py --mode hierarchical --config config/hierarchical_robust_ablation.yaml
```

Experiment results are saved in `results/`. Reported results are retained separately from newly generated runs. Previous experiments and superseded files remain in the Git history. The November Poincaré experiment is historical evidence; use the revision cited in Appendix B to reproduce that exact configuration. The current temporal code retains the GRU baseline and attention variant.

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
& $serving -m monitoring.multi_model_replay --all --labels data/demo/synthetic_outcomes.csv

& $serving api.py serve
```

On macOS/Linux, set the same environment variables with `export NAME=value` instead of `$env:NAME`.

The monitoring dashboard compares three classifiers and two clustering models across five simulated batches.

Simulated monitoring results are illustrative and do not establish real-world model performance.

## 8. Report and Results

- [Final Report](report/main.pdf)
- [Data Dictionary](synth_data_dict.md)
- [EDA and Cleaning Results](results/eda_cleaning/)
- [Classification Results](results/)
- [Optuna Results](results/best_configs_optuna/)
- [K-Means Experiments](docs/segmentation.md)
- [Hierarchical Clustering Method](docs/hierarchical_clustering.md)
- [Historical Ward Results](clustering_research/hierarchical/)

Development and documentation included AI assistance; the earlier repository history preserves the original work and attribution.

To compile the report locally (a TeX installation with Vietnamese T5 font support is required):

```bash
cd report
latexmk -pdf main.tex
```

Alternatively, upload the contents of `report/` to Overleaf and compile `main.tex` using pdfLaTeX.
