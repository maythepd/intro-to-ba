"""
Experiment runner utilities and model factory for Digital Bank Churn Prediction.
Orchestrates single runs, K-Fold cross-validation, multi-model comparisons, and ablation suites.
"""

import copy
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd

from config import (
    ModelConfig,
    PipelineConfig,
    UnifiedConfig,
)
from models import (
    LogisticRegressionChurnModel,
    RandomForestChurnModel,
    XGBoostChurnModel,
    LinearSVMChurnModel,
)
from preprocessing import pipeline


MODEL_REGISTRY = {
    "xgboost": XGBoostChurnModel,
    "lr": LogisticRegressionChurnModel,
    "rf": RandomForestChurnModel,
    "svm": LinearSVMChurnModel,
    "linear_svm": LinearSVMChurnModel,
}


AnyChurnModel = Union[XGBoostChurnModel, LogisticRegressionChurnModel, RandomForestChurnModel, LinearSVMChurnModel]


def build_model(
    model_type: str,
    model_cfg: Union[Dict[str, Any], ModelConfig],
    features_cfg: PipelineConfig,
    y_train: pd.Series,
) -> AnyChurnModel:
    """
    Factory: instantiates the correct model class from model_type string.
    Dynamically extracts hyperparameter overrides from ModelConfig or dict.
    For XGBoost, also handles scale_pos_weight adjustment when SMOTE is disabled.
    """
    model_type = model_type.lower()
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from: {list(MODEL_REGISTRY.keys())}")

    if isinstance(model_cfg, ModelConfig):
        params = copy.deepcopy(model_cfg.get_params_for_model(model_type))
        early_stopping = model_cfg.early_stopping_rounds
        use_focal = model_cfg.use_focal_loss
        focal_gamma = model_cfg.focal_gamma
        focal_alpha = model_cfg.focal_alpha
    else:

        if model_type == "xgboost":
            params = copy.deepcopy(model_cfg.get("xgboost_params") or model_cfg.get("params") or {})
        elif model_type in ("lr", "logistic_regression"):
            params = copy.deepcopy(
                model_cfg.get("lr_params")
                or (model_cfg.get("params") if model_cfg.get("name") in ("lr", "logistic_regression") else {})
            )
        elif model_type in ("svm", "linear_svm"):
            params = copy.deepcopy(
                model_cfg.get("svm_params")
                or (model_cfg.get("params") if model_cfg.get("name") in ("svm", "linear_svm") else {})
            )
        else:
            params = copy.deepcopy(
                model_cfg.get("rf_params")
                or (model_cfg.get("params") if model_cfg.get("name") in ("rf", "random_forest") else {})
            )
        early_stopping = model_cfg.get("early_stopping_rounds", 30)
        use_focal = bool(model_cfg.get("use_focal_loss", False) or model_cfg.get("focal_loss", {}).get("enabled", False))
        focal_gamma = float(model_cfg.get("focal_gamma") or model_cfg.get("focal_loss", {}).get("gamma", 2.0))
        focal_alpha = float(model_cfg.get("focal_alpha") or model_cfg.get("focal_loss", {}).get("alpha", 0.25))

    if use_focal and model_type in ("xgboost", "lr", "logistic_regression"):
        params["use_focal_loss"] = True
        params["focal_gamma"] = focal_gamma
        params["focal_alpha"] = focal_alpha

    if model_type == "xgboost":
        if not features_cfg.enable_smote and "scale_pos_weight" in params:
            neg_count = (y_train == 0).sum()
            pos_count = (y_train == 1).sum()
            params["scale_pos_weight"] = float(round(neg_count / max(1, pos_count), 2))
        return XGBoostChurnModel(params=params, early_stopping_rounds=early_stopping)

    elif model_type in ("lr", "logistic_regression"):
        return LogisticRegressionChurnModel(params=params if params else None)

    elif model_type in ("svm", "linear_svm"):
        return LinearSVMChurnModel(params=params if params else None)

    else:
        return RandomForestChurnModel(params=params if params else None)



_build_model = build_model


def run_single_experiment(
    df: pd.DataFrame,
    features_cfg: PipelineConfig,
    model_cfg: Union[Dict[str, Any], ModelConfig],
    experiment_name: str,
    model_type: str = "xgboost",
    run_cv: bool = False,
    threshold: float = 0.5,
) -> Tuple[Dict[str, Any], AnyChurnModel, pd.DataFrame]:
    """
    Executes a single experiment:
      1. Prepares train/val/test sets using FeatureEngineeringPipeline and DataSplitter.
      2. Instantiates and trains the requested model (xgboost | lr | rf).
      3. Evaluates metrics on held-out test partition at specified threshold.
      4. Optionally evaluates K-Fold Cross-Validation.
      5. Extracts feature importances.
    """
    print(
        f"\n>>> Running Experiment: [{experiment_name}] | Model: {model_type.upper()}"
        + (f" | Threshold: {threshold:.2f}" if threshold != 0.5 else "")
    )
    pipe = pipeline.FeatureEngineeringPipeline(features_cfg)
    res = pipe.prepare_train_test(df)

    model = build_model(model_type, model_cfg, features_cfg, res.y_train_resampled)


    X_val = res.X_val
    y_val = res.y_val

    fit_kwargs: Dict[str, Any] = {
        "X_train": res.X_train_resampled,
        "y_train": res.y_train_resampled,
        "X_val": X_val,
        "y_val": y_val,
        "verbose": False,
    }
    if getattr(features_cfg, "enable_sample_weighting", False) and res.sample_weight_resampled is not None:
        fit_kwargs["sample_weight"] = res.sample_weight_resampled

    model.fit(**fit_kwargs)

    metrics = model.evaluate(res.X_test, res.y_test, threshold=threshold)
    metrics["Experiment"] = experiment_name
    metrics["Model"] = model_type.upper()
    metrics["Threshold"] = round(threshold, 2)
    metrics["Num_Features"] = len(res.model_features)
    metrics["X_train_Shape"] = f"{res.X_train_resampled.shape[0]}x{res.X_train_resampled.shape[1]}"
    if res.X_val is not None:
        metrics["X_val_Shape"] = f"{res.X_val.shape[0]}x{res.X_val.shape[1]}"
    metrics["X_test_Shape"] = f"{res.X_test.shape[0]}x{res.X_test.shape[1]}"
    metrics["SMOTE_Applied"] = features_cfg.enable_smote


    if run_cv and getattr(features_cfg, "enable_cv", False) and not features_cfg.enable_feature_selection:
        k_folds = getattr(features_cfg, "cv_folds", 5)
        print(f"    Evaluating {k_folds}-Fold Stratified Cross-Validation on training set...")
        try:
            cv_source_df = res.train_val_df if res.train_val_df is not None else (
                res.train_df if res.train_df is not None else df
            )
            cv_res = pipe.cross_validate(
                df=cv_source_df,
                model_builder=lambda p_cfg, y_tr: build_model(model_type, model_cfg, p_cfg, y_tr),
                n_splits=k_folds,
                verbose=False,
            )
            metrics["CV_ROC_AUC"] = round(cv_res.mean_metrics.get("ROC_AUC", 0.0), 4)
            metrics["CV_ROC_AUC_Std"] = round(cv_res.std_metrics.get("ROC_AUC", 0.0), 4)
            metrics["CV_PR_AUC"] = round(cv_res.mean_metrics.get("PR_AUC", 0.0), 4)
            metrics["CV_F1"] = round(cv_res.mean_metrics.get("F1_Score", 0.0), 4)
            print(
                f"    {k_folds}-Fold CV Scores  | "
                f"ROC-AUC: {metrics['CV_ROC_AUC']} ± {metrics['CV_ROC_AUC_Std']} | "
                f"PR-AUC: {metrics['CV_PR_AUC']} | "
                f"F1: {metrics['CV_F1']}"
            )
        except Exception as e:
            print(f"    [WARN] CV execution skipped: {e}")


    imp_type = "gain" if model_type == "xgboost" else "gini" if model_type == "rf" else "coefficient"
    df_imp = model.get_feature_importances(importance_type=imp_type)



    p_te = model.predict_proba(res.X_test)
    model.last_test_y = res.y_test.values
    model.last_test_prob = p_te[:, 1] if getattr(p_te, "ndim", 1) > 1 else p_te
    if res.X_val is not None:
        p_va = model.predict_proba(res.X_val)
        model.last_val_y = res.y_val.values
        model.last_val_prob = p_va[:, 1] if getattr(p_va, "ndim", 1) > 1 else p_va
    else:

        p_tr = model.predict_proba(res.X_train)
        model.last_val_y = res.y_train.values
        model.last_val_prob = p_tr[:, 1] if getattr(p_tr, "ndim", 1) > 1 else p_tr


    model.auxiliary_nonlinear_metrics = res.auxiliary_nonlinear_metrics
    if res.auxiliary_nonlinear_metrics:
        aux = res.auxiliary_nonlinear_metrics
        if "ROC_AUC" in aux:
            metrics["Aux_ROC_AUC"] = aux["ROC_AUC"]
            metrics["Aux_PR_AUC"] = aux["PR_AUC"]
            metrics["Aux_F1"] = aux["F1_Score"]
            metrics["Aux_Recall"] = aux["Recall"]

    print(
        f"    Test Set Scores   | "
        f"Features: {metrics['Num_Features']} | "
        f"ROC-AUC: {metrics['ROC_AUC']:.4f} | "
        f"PR-AUC: {metrics['PR_AUC']:.4f} | "
        f"F1-Score: {metrics['F1_Score']:.4f} | "
        f"Recall: {metrics['Recall']:.4f}"
    )

    return metrics, model, df_imp


def run_model_comparison(
    df: pd.DataFrame,
    base_config: UnifiedConfig,
) -> Tuple[pd.DataFrame, Dict[str, AnyChurnModel], Dict[str, pd.DataFrame]]:
    """
    Trains LR, RF, and XGBoost on the same default feature pipeline and compares metrics side-by-side.
    This is the canonical model-selection benchmark for Module 5 of the project.
    """
    model_types = [
        ("Logistic Regression", "lr"),
        ("Random Forest", "rf"),
        ("XGBoost", "xgboost"),
    ]

    results: List[Dict[str, Any]] = []
    models_dict: Dict[str, AnyChurnModel] = {}
    importances_dict: Dict[str, pd.DataFrame] = {}

    feat_cfg = copy.deepcopy(base_config.features)
    model_dict = copy.deepcopy(base_config.model.__dict__)
    run_cv = getattr(feat_cfg, "enable_cv", True)

    for name, mtype in model_types:
        metrics, trained_model, df_imp = run_single_experiment(
            df=df,
            features_cfg=copy.deepcopy(feat_cfg),
            model_cfg=copy.deepcopy(model_dict),
            experiment_name=name,
            model_type=mtype,
            run_cv=run_cv,
            threshold=base_config.model.decision_threshold,
        )
        results.append(metrics)
        models_dict[name] = trained_model
        importances_dict[name] = df_imp

    df_results = pd.DataFrame(results)
    return df_results, models_dict, importances_dict


def ablation_cases():
    base = {
        "enable_domain_features": False,
        "enable_psychology_features": False,
        "enable_clustering_features": False,
        "enable_pca_features": False,
        "enable_sample_weighting": False,
    }
    return {
        "Raw Kaggle Only (10 Base)": {**base, "use_raw_kaggle_features_only": True},
        "Post-ETL Base (No Domain/Psych/Geom)": base,
        "Domain + Psych Only (No Geom/SW)": {
            "enable_clustering_features": False, "enable_pca_features": False,
            "enable_sample_weighting": False,
        },
        "Full Config (Default)": {},
        "- PCA Manifold": {"enable_pca_features": False},
        "- Cluster Geometry": {"enable_clustering_features": False},
        "- Psychology Proxies": {"enable_psychology_features": False},
        "- Domain Features (All 4)": {"enable_domain_features": False},
        "- Domain: Behavioral Momentum": {"enable_behavioral_momentum": False},
        "- Domain: Customer Friction": {"enable_customer_friction": False},
        "- Domain: Product Portfolio": {"enable_product_bundling": False},
        "- Domain: Risk Interactions": {"enable_risk_interactions": False},
        "- Sample Weighting": {"enable_sample_weighting": False},
        "- Target Encoding": {"enable_target_encoding": False},
        "- One-Hot Encoding": {"enable_one_hot_encoding": False},
        "- Skewness & Scaling": {"enable_skewness": False, "enable_scaling": False},
        "+ Top-50 Selection (MI-Pearson)": {
            "enable_feature_selection": True, "top_k_features": 50,
            "feature_selection_metric": "MI_Pearson_Hybrid",
        },
        "+ Quant Signals": {"enable_quant_signals": True, "enable_quant_signal_features": True},
        "+ Fisher LDA": {"enable_lda_features": True},
        "+ SMOTE Oversampling": {"enable_smote": True},
        "+ Quant + Fisher LDA": {
            "enable_quant_signals": True, "enable_quant_signal_features": True, "enable_lda_features": True,
        },
        "+ Quant + LDA + SMOTE": {
            "enable_quant_signals": True, "enable_quant_signal_features": True,
            "enable_lda_features": True, "enable_smote": True,
        },
        "+ Temporal Embeddings (Bi-GRU)": {"enable_temporal_embeddings": True},
        "+ GNN Embeddings (GAT)": {"enable_gnn_embeddings": True},
    }


def experiment_config(base_config, name):
    config = copy.deepcopy(base_config)
    for key, value in ablation_cases()[name].items():
        setattr(config.features, key, value)
    return config


def run_ablation_suite(df, base_config, model_type="xgboost", cases=None):
    names = list(ablation_cases()) if cases is None else cases
    results, models, importances = [], {}, {}
    for name in names:
        config = experiment_config(base_config, name)
        metrics, model, importance = run_single_experiment(
            df, config.features, config.model, name, model_type,
            threshold=config.model.decision_threshold,
        )
        metrics["Ablation"] = name
        metrics["Model_Type"] = model_type
        results.append(metrics)
        models[name] = model
        importances[name] = importance
    frame = pd.DataFrame(results)
    baseline = frame.loc[frame["Ablation"].eq("Full Config (Default)")]
    if not baseline.empty:
        for metric, delta in [("ROC_AUC", "Delta_ROC_AUC"), ("PR_AUC", "Delta_PR_AUC"), ("F1_Score", "Delta_F1")]:
            frame[delta] = (frame[metric] - baseline.iloc[0][metric]).round(4)
    return frame, models, importances


def threshold_scan(models):
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score,
    )
    rows = []
    labels = {"Logistic Regression": ("LR", "lr"), "Random Forest": ("RF", "rf"), "XGBoost": ("XGBoost", "xgboost")}
    for name, model in models.items():
        label, model_type = labels[name]
        y, prob = model.last_test_y, model.last_test_prob
        for threshold in [round(i / 100, 2) for i in range(15, 61, 5)]:
            pred = prob >= threshold
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            rows.append({
                "Model": label, "Model_Type": model_type, "Threshold": threshold, "Flagged": int(pred.sum()),
                "ROC_AUC": roc_auc_score(y, prob), "PR_AUC": average_precision_score(y, prob),
                "F1_Score": f1_score(y, pred, zero_division=0),
                "Precision": precision_score(y, pred, zero_division=0),
                "Recall": recall_score(y, pred, zero_division=0),
                "Accuracy": accuracy_score(y, pred),
                "Balanced_Accuracy": balanced_accuracy_score(y, pred),
                "Log_Loss": log_loss(y, prob), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            })
    frame = pd.DataFrame(rows)
    for col in frame.select_dtypes(include=["floating"]).columns:
        frame[col] = frame[col].map(lambda value: round(float(value), 4))
    return frame
