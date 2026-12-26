import argparse
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import pandas as pd
from config import load_unified_config
from models.logistic_regression import LogisticRegressionChurnModel
from models.random_forest import RandomForestChurnModel
from models.xgboost import XGBoostChurnModel
from models.recall_eval import compute_decile_lift_table
from preprocessing.pipeline import DataSplitter, FeatureEngineeringPipeline, raw_kaggle_columns
from utils.experiments import experiment_config, threshold_scan

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "lr": ("Logistic Regression", "LR", LogisticRegressionChurnModel, "pkl"),
    "rf": ("Random Forest", "RF", RandomForestChurnModel, "pkl"),
    "xgboost": ("XGBoost", "XGBoost", XGBoostChurnModel, "json"),
}


def tuned_holdout(data, config):
    if config.use_raw_kaggle_features_only:
        data = raw_kaggle_columns(data, config.target_col, config.group_col)
    split = DataSplitter(
        test_size=config.test_size, val_size=config.val_size,
        stratify=config.stratify, random_state=config.random_state,
        group_col=config.group_col,
    ).train_val_test_split(data, target_col=config.target_col)
    pool = pd.concat([split.train_df, split.val_df], ignore_index=True)
    pipeline = FeatureEngineeringPipeline(config, fold_id="final", verbose=False)
    pipeline.fit(pool, target_col=config.target_col)
    features = pipeline.extract_model_features(pipeline.transform(pool))
    test = pipeline.transform(split.test_df)
    return test[features], test[config.target_col]


def score_model(name, path, features, target, reference):
    model = MODELS[name][2]().load(path)
    if list(features.columns) != list(model.feature_names_):
        raise ValueError(f"{path}: feature columns differ from checkpoint")
    values = model.evaluate(features, target, threshold=0.35)
    differences = [key for key, value in values.items() if value != reference[key]]
    if len(features.columns) != reference["Num_Features"] or differences:
        raise ValueError(f"{path}: reference mismatch: {differences}")
    model.last_test_y = target.to_numpy()
    model.last_test_prob = model.predict_proba(features)
    return model, {"Num_Features": features.shape[1], **values}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/reproduced/verification")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data/full_bank_data.csv")
    base = load_unified_config(ROOT / "config/config.yaml")
    results = ROOT / "results"
    default = pd.read_csv(results / "ablation_all_models.csv")
    default = default[default["Ablation"] == "Full Config (Default)"]
    tuned = pd.read_csv(results / "best_configs_optuna/best_configs_optuna_summary.csv")
    holdout = FeatureEngineeringPipeline(base.features, verbose=False).prepare_train_test(data)
    rows, predictions, lift_tables, default_models = [], [], [], {}
    for study in ("Default", "Tuned"):
        for name, (label, report_label, _, extension) in MODELS.items():
            if study == "Default":
                path = ROOT / f"models/saved/{name}_churn.{extension}"
                if name == "xgboost" and not path.is_file():
                    print("Default XGBoost: final checkpoint unavailable.")
                    continue
                reference = default[default["Model_Type"] == name].iloc[0]
                features, target = holdout.X_test, holdout.y_test
            else:
                reference = tuned[tuned["Model"] == report_label].iloc[0]
                path = results / f"best_configs_optuna/{name}/{name}_churn.{extension}"
                features, target = tuned_holdout(data, experiment_config(base, reference["Config"]).features)
            model, values = score_model(name, path, features, target, reference)
            rows.append({"Study": study, "Model": report_label, **values})
            predictions.append(pd.DataFrame({"Study": study, "Model": report_label,
                                             "actual": model.last_test_y, "probability": model.last_test_prob}))
            if study == "Default":
                default_models[label] = model
            else:
                lift = compute_decile_lift_table(model.last_test_y, model.last_test_prob)
                archived = pd.read_csv(path.parent / f"{name}_decile_lift_table.csv")
                pd.testing.assert_frame_equal(lift, archived, check_dtype=False)
                lift_tables.append(lift.assign(Model=report_label))
            print(f"{study} {report_label}: matches report", flush=True)
    thresholds = threshold_scan(default_models)
    archived = pd.read_csv(results / "threshold_ablation.csv")
    for name in thresholds["Model_Type"].unique():
        actual = thresholds[thresholds["Model_Type"] == name].reset_index(drop=True)
        expected = archived[archived["Model_Type"] == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False)
    pd.DataFrame(rows).to_csv(output / "checkpoint_metrics.csv", index=False)
    thresholds.to_csv(output / "checkpoint_thresholds.csv", index=False)
    pd.concat(lift_tables, ignore_index=True).to_csv(output / "tuned_lift.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    print(f"Verified {len(rows)} checkpoints, {len(thresholds)} report thresholds, 30 tuned lift rows. Results: {output}")


if __name__ == "__main__":
    main()
