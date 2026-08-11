import argparse
import json

import pandas as pd
import yaml
from autogluon.tabular import TabularPredictor
from sklearn.metrics import classification_report, confusion_matrix


def load_params(path="params.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of a trained AutoGluon predictor")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    params = load_params()
    label_col = params["paths"]["label_column"]

    predictor = TabularPredictor.load(args.model)
    df = pd.read_csv(args.data)
    y = df[label_col]
    X = df.drop(columns=[label_col])
    pred = predictor.predict(X)

    cm = confusion_matrix(y, pred).tolist()
    report = classification_report(y, pred, output_dict=True, zero_division=0)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"confusion_matrix": cm, "report": report}, f, indent=2)
    print("Evaluation written to", args.out)


if __name__ == "__main__":
    main()
