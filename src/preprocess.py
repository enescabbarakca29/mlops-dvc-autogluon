import argparse
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.read_csv(args.inp)
    df = df.dropna().reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}, shape={df.shape}")


if __name__ == "__main__":
    main()
