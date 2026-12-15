from pathlib import Path

import pandas as pd
import yaml
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def main():
    params = yaml.safe_load(open("params.yaml"))["prepare"]

    raw_dir = Path("data/raw")
    out_dir = Path("data/processed")
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download raw data and keep a copy
    df = fetch_openml(name="adult", version=2, as_frame=True).frame
    df.to_csv(raw_dir / "adult.csv", index=False)

    # 2. Clean: underscores in column names, binary target, drop a weight column
    df.columns = [c.replace("-", "_") for c in df.columns]
    df["class"] = (df["class"] == ">50K").astype(int)
    df = df.drop(columns=["fnlwgt"])

    # 3. Split (stratified keeps the class balance equal in both sets)
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["class"],
    )
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    print(f"train: {train.shape}, test: {test.shape}")


if __name__ == "__main__":
    main()