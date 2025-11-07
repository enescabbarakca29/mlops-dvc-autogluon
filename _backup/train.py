import os, yaml, pandas as pd
from autogluon.tabular import TabularPredictor

with open("params.yaml","r",encoding="utf-8") as f:
    params = yaml.safe_load(f)

train_csv = params["paths"]["processed_csv"]
label = params["paths"]["label"]
train_params = params["train"]

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

train_df = pd.read_csv(train_csv)

predictor = TabularPredictor(label=label, eval_metric=train_params.get("eval_metric","auto"))
predictor = predictor.fit(
    train_df,
    time_limit=train_params.get("time_limit"),
    presets=train_params.get("presets","medium_quality_faster_train"),
    problem_type=train_params.get("problem_type","auto"),
)

predictor.save("models/AutogluonModel")
leader = predictor.leaderboard(silent=True)
leader.to_csv("reports/leaderboard.csv", index=False)
best = predictor.get_model_best()
with open("reports/best_model.txt","w",encoding="utf-8") as f:
    f.write(str(best))
print("Training completed. Best:", best)
