import os, yaml, pandas as pd
from sklearn.model_selection import train_test_split

with open("params.yaml","r",encoding="utf-8") as f:
    params = yaml.safe_load(f)

raw_csv = params["paths"]["raw_csv"]
train_csv = params["paths"]["processed_csv"]
test_csv = params["paths"]["test_csv"]
os.makedirs(os.path.dirname(train_csv), exist_ok=True)

df = pd.read_csv(raw_csv)
train_df, test_df = train_test_split(
    df,
    test_size=params["split"]["test_size"],
    random_state=params["split"]["random_state"],
    shuffle=True,
)
train_df.to_csv(train_csv, index=False)
test_df.to_csv(test_csv, index=False)
print(f"Saved {train_csv} and {test_csv}")
