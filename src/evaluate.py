import json, yaml, pandas as pd
from autogluon.tabular import TabularPredictor

with open("params.yaml","r",encoding="utf-8") as f:
    params = yaml.safe_load(f)

label = params["paths"]["label"]
test_csv = params["paths"]["test_csv"]

predictor = TabularPredictor.load("models/AutogluonModel")
test_df = pd.read_csv(test_csv)
metrics = predictor.evaluate(test_df, silent=True)

with open("reports/metrics.json","w",encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print("Evaluation metrics written to reports/metrics.json")
