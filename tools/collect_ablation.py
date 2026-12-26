from pathlib import Path
import pandas as pd

from utils.experiments import ablation_cases


def main():
    root = Path("results/reproduced/ablation")
    labels = {"lr": "LR", "rf": "RF", "xgboost": "XGBoost"}
    frames = []
    for model_type, label in labels.items():
        frame = pd.read_csv(root / model_type / f"{model_type}_ablation_metrics.csv")
        if set(frame["Ablation"]) != set(ablation_cases()) or len(frame) != len(ablation_cases()):
            raise ValueError(f"Incomplete ablation: {model_type}")
        frame["Model"] = label
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result["Ablation"] = pd.Categorical(result["Ablation"], categories=list(ablation_cases()), ordered=True)
    result["Model_Type"] = pd.Categorical(result["Model_Type"], categories=list(labels), ordered=True)
    result.sort_values(["Ablation", "Model_Type"]).to_csv(root / "ablation_all_models.csv", index=False)
    print(root / "ablation_all_models.csv")


if __name__ == "__main__":
    main()
