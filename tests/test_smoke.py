from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_params():
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def test_params_yaml_is_valid():
    params = _load_params()
    assert "paths" in params
    assert "train" in params
    assert params["paths"]["label_column"]


def test_raw_data_has_label_column():
    params = _load_params()
    label_col = params["paths"]["label_column"]
    df = pd.read_csv(ROOT / "data" / "raw" / "data.csv")
    assert label_col in df.columns
    assert len(df) > 0


def test_new_data_matches_schema():
    base = pd.read_csv(ROOT / "data" / "raw" / "data.csv")
    new = pd.read_csv(ROOT / "data" / "raw" / "new_data.csv")
    assert list(base.columns) == list(new.columns)


def test_preprocess_is_passthrough(tmp_path):
    import subprocess
    import sys

    out_path = tmp_path / "train.csv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "preprocess.py"),
            "--in",
            str(ROOT / "data" / "raw" / "data.csv"),
            "--out",
            str(out_path),
        ],
        check=True,
    )
    original = pd.read_csv(ROOT / "data" / "raw" / "data.csv")
    processed = pd.read_csv(out_path)
    assert processed.shape == original.shape
