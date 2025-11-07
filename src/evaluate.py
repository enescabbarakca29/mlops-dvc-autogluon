import argparse, json, joblib, pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

clf = joblib.load(args.model)
df = pd.read_csv(args.data)
X = df[[c for c in df.columns if c != "label"]]
y = df["label"]
pred = clf.predict(X)

cm = confusion_matrix(y, pred).tolist()
report = classification_report(y, pred, output_dict=True)

with open(args.out, "w", encoding="utf-8") as f:
    json.dump({"confusion_matrix": cm, "report": report}, f, indent=2)
print("Evaluation written to", args.out)
