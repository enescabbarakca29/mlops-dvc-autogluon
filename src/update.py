"""Simulates a production scenario: new labeled data arrives after deployment,
the model is retrained on old+new data, and the accuracy shift is tracked in MLflow.
"""
import argparse
import json
import os

import mlflow
import pandas as pd
import yaml
from autogluon.tabular import TabularDataset, TabularPredictor


def load_params(path="params.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True, help="Path to the already-trained predictor (kept for lineage)")
    p.add_argument("--train-data", required=True)
    p.add_argument("--new-data", required=True)
    p.add_argument("--metrics", required=True, help="Existing reports/metrics.json containing the initial accuracy")
    p.add_argument("--out-model", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    params = load_params()
    label_col = params["paths"]["label_column"]
    train_cfg = params["train"]
    mlflow_cfg = params.get("mlflow", {})

    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "mlops_dvc_autogluon_pipeline"))

    with open(args.metrics, "r", encoding="utf-8") as f:
        accuracy_initial = json.load(f)["accuracy"]

    train_df = pd.read_csv(args.train_data)
    new_df = pd.read_csv(args.new_data)
    combined_df = pd.concat([train_df, new_df], ignore_index=True)

    os.makedirs(args.out_model, exist_ok=True)

    with mlflow.start_run(run_name="runtime_update"):
        mlflow.log_params(
            {
                "update_strategy": "retrain_on_old_plus_new_data",
                "rows_before": len(train_df),
                "rows_after": len(combined_df),
            }
        )
        mlflow.log_metric("accuracy_initial", accuracy_initial)

        predictor_v2 = TabularPredictor(
            label=label_col,
            path=args.out_model,
        ).fit(
            TabularDataset(combined_df),
            time_limit=train_cfg["time_limit"],
            presets=train_cfg["presets"],
        )

        perf = predictor_v2.evaluate(TabularDataset(combined_df))
        accuracy_after_update = float(perf.get("accuracy", list(perf.values())[0]))

        mlflow.log_metric("accuracy_after_update", accuracy_after_update)
        mlflow.log_artifacts(args.out_model, artifact_path="predictor_v2")

    result = {
        "accuracy_initial": accuracy_initial,
        "accuracy_after_update": accuracy_after_update,
        "rows_before": len(train_df),
        "rows_after": len(combined_df),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Update comparison written to", args.out)


if __name__ == "__main__":
    main()
