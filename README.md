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
| `clustering_research/` | Segmentation experiments |
| `model_development/` | Earlier classification experiments and serving checkpoints |
| `config/` | Pipeline and model configurations |
| `api/` | FastAPI backend |
| `frontend/` | React dashboard |
| `demo_data/` | Synthetic monitoring data |
| `monitoring/` | Model performance and data drift monitoring |
| `results/` | Experiment results |
| `report/` | Final report and LaTeX source |

## 3. Installation

Requirements: Python 3.11 and Node.js (for local frontend development).

```bash
git clone https://github.com/maythepd/intro-to-ba.git
cd intro-to-ba
pip install -r requirements.txt
pip install jupyter faker
```

Use a separate Python environment for serving dependencies.

## 4. Dataset Preparation

Download the [project dataset from Kaggle](https://www.kaggle.com/datasets/maythepd/full-dataset-intro2ba) and extract the files into:

```text
data/full_dataset/
├── kaggle_bank_churn.csv
├── accounts.csv
├── login.csv
├── transactions.csv
├── savings_cycles.csv
├── complaints.csv
└── customer_context.csv
```

Keep `generation_manifest.json` if available.

See the [Data Dictionary](synth_data_dict.md) for field definitions and business rules.

## 5. Analytical Pipeline

Run all commands from the repository root.

### 5.1. Data Generation, EDA and Cleaning

Open and run the following notebooks:

| Notebook | Purpose |
|---|---|
| `notebooks/synthetic_bank_data.ipynb` | Generate synthetic banking data using seed 42 |
| `notebooks/eda.ipynb` | Exploratory analysis, data validation and cleaning |

Data generation is optional if the complete dataset has already been downloaded. Regeneration overwrites the synthetic CSV files.

EDA and cleaning results are saved in `results/eda_cleaning/`.

### 5.2. Feature Engineering and Classification

Preprocessing, data splitting and feature engineering are integrated into the classification pipeline.

```bash
# Model comparison
python main.py --mode compare

# Individual models
python main.py --mode train --model-type lr
python main.py --mode train --model-type rf
python main.py --mode train --model-type xgboost

# Feature ablation and hyperparameter tuning
python main.py --mode ablation --model-type xgboost
python main.py --mode tune --model-type xgboost
```

Pipeline settings are defined in `config/config.yaml`.

Use `--rebuild-dataset` to rebuild the aggregated dataset from the raw tables.

### 5.3. Customer Segmentation

```bash
# K-Means
python main.py --mode segmentation

# Hierarchical clustering
python main.py --mode hierarchical --config config/hierarchical_final.yaml
```

Experiment results are saved in `results/`.

## 6. Application Deployment

The application is deployed on Render and can be accessed through the live demo links above.

To run it locally, install the serving dependencies in a separate Python environment:

```bash
pip install -r requirements-serving.txt

python -m api.prepare_module5 --download
python -m api.official_data --download
python -m api.segmentation_service

python api.py serve
```

- Local dashboard: http://localhost:5173
- Local API: http://localhost:8000/docs

The application uses the saved XGBoost checkpoint in `model_development/` and separately fitted K-Means and hierarchical segmentation models.

Deployment settings are defined in `render.yaml`.

## 7. Model Monitoring

After preparing the serving artifacts, generate the monitoring dataset and simulated outcomes:

```bash
pip install -r requirements-demo.txt

python -m api.prepare_challengers --verify-study
python -m demo_data.generate --multiplier 10 --max-samples 10000 --seed 42
python -m demo_data.validate
python -m demo_data.labels --seed 4242
```

Configure the monitoring database and environment variables using `.env.example`, then run:

```bash
python -m monitoring.migrate
python -m monitoring.multi_model_replay --all --labels data/demo/synthetic_outcomes.csv
```

The monitoring dashboard compares three classifiers and two clustering models across five simulated batches.

Simulated monitoring results are illustrative and do not establish real-world model performance.

## 8. Report and Results

- [Final Report](report/main.pdf)
- [Data Dictionary](synth_data_dict.md)
- [EDA and Cleaning Results](results/eda_cleaning/)
- [Classification Results](results/)
- [Optuna Results](results/best_configs_optuna/)
- [K-Means Experiments](docs/segmentation.md)
- [Hierarchical Clustering Experiments](clustering_research/hierarchical/)

To compile the report locally:

```bash
cd report
latexmk -pdf main.tex
```

Alternatively, upload the contents of `report/` to Overleaf and compile `main.tex` using pdfLaTeX.
