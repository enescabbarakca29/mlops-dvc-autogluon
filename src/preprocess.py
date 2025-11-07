import argparse, pandas as pd, os
parser = argparse.ArgumentParser()
parser.add_argument("--in", dest="inp", required=True)
parser.add_argument("--out", dest="out", required=True)
args = parser.parse_args()

os.makedirs(os.path.dirname(args.out), exist_ok=True)
df = pd.read_csv(args.inp)
# Basitçe aynen kopyala (ileride temizlik/feature eklenebilir)
df.to_csv(args.out, index=False)
print(f"Wrote {args.out}, shape={df.shape}")
