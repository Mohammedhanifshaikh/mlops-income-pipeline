import argparse

import httpx
import pandas as pd

FIELDS = ["age", "workclass", "education", "education_num", "marital_status",
          "occupation", "relationship", "race", "sex", "capital_gain",
          "capital_loss", "hours_per_week", "native_country"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--drift", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv("data/processed/test.csv").sample(a.n, random_state=1)

    if a.drift:
        # Pretend the user base changed: older, longer hours, more singles
        df["age"] = (df["age"] + 18).clip(upper=90)
        df["hours_per_week"] = (df["hours_per_week"] + 15).clip(upper=99)
        idx = df.sample(frac=0.6, random_state=2).index
        df.loc[idx, "marital_status"] = "Never-married"

    ok = 0
    with httpx.Client(timeout=120) as client:
        for rec in df[FIELDS].to_dict("records"):
            payload = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                       for k, v in rec.items()}
            r = client.post(f"{a.url}/predict", json=payload)
            ok += r.status_code == 200
    print(f"sent {len(df)} requests, {ok} succeeded (drift={a.drift})")


if __name__ == "__main__":
    main()