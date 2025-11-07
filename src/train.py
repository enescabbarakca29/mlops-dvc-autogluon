import argparse, os, json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", required=True)
p.add_argument("--metrics", required=True)
args = p.parse_args()

os.makedirs(os.path.dirname(args.model), exist_ok=True)
os.makedirs(os.path.dirname(args.metrics), exist_ok=True)

df = pd.read_csv(args.data)
X = df[[c for c in df.columns if c != "label"]]
y = df["label"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)

clf = LogisticRegression(max_iter=1000)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
acc = accuracy_score(yte, pred)

joblib.dump(clf, args.model)
with open(args.metrics, "w", encoding="utf-8") as f:
    json.dump({"accuracy": float(acc)}, f, indent=2)
print("Accuracy:", acc)
