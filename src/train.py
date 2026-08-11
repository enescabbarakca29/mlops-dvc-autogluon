import argparse
import json
import os

import mlflow
import pandas as pd
import yaml
from autogluon.tabular import TabularDataset, TabularPredictor
from sklearn.model_selection import train_test_split


def load_params(path="params.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True, help="Output directory for the AutoGluon predictor")
    p.add_argument("--metrics", required=True)
    args = p.parse_args()

    params = load_params()
    label_col = params["paths"]["label_column"]
    train_cfg = params["train"]
    split_cfg = params["split"]
    mlflow_cfg = params.get("mlflow", {})

    os.makedirs(args.model, exist_ok=True)
    os.makedirs(os.path.dirname(args.metrics), exist_ok=True)

    df = pd.read_csv(args.data)
    train_df, test_df = train_test_split(
        df, test_size=split_cfg["test_size"], random_state=split_cfg["random_state"]
    )
    test_out = os.path.join(os.path.dirname(args.data), "test.csv")
    test_df.to_csv(test_out, index=False)

    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "mlops_dvc_autogluon_pipeline"))

    with mlflow.start_run(run_name="train"):
        mlflow.log_params(
            {
                "presets": train_cfg["presets"],
                "time_limit": train_cfg["time_limit"],
                "eval_metric": train_cfg["eval_metric"],
                "label_column": label_col,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
            }
        )

        predictor = TabularPredictor(
            label=label_col,
            path=args.model,
            problem_type=None if train_cfg["problem_type"] == "auto" else train_cfg["problem_type"],
            eval_metric=None if train_cfg["eval_metric"] == "auto" else train_cfg["eval_metric"],
        ).fit(
            TabularDataset(train_df),
            time_limit=train_cfg["time_limit"],
            presets=train_cfg["presets"],
        )

        perf = predictor.evaluate(TabularDataset(test_df))
        accuracy = float(perf.get("accuracy", list(perf.values())[0]))

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_artifacts(args.model, artifact_path="predictor")

    with open(args.metrics, "w", encoding="utf-8") as f:
        json.dump({"accuracy": accuracy}, f, indent=2)

    print("Accuracy:", accuracy)


if __name__ == "__main__":
    main()
