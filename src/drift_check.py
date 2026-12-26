import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

REF_PATH = "data/processed/train.csv"
LOG_PATH = "logs/predictions.jsonl"
ALPHA = 0.05          # significance level for each feature test
MIN_ROWS = 100        # don't judge drift on tiny samples
DRIFT_SHARE = 0.20    # dataset counts as drifted if >20% of features drifted
RARE_CUTOFF = 0.02    # categories below 2% of reference rows become "other"


def main():
    ref = pd.read_csv(REF_PATH).drop(columns=["class"])
    cur = pd.read_json(LOG_PATH, lines=True, convert_dates=False)

    if len(cur) < MIN_ROWS:
        sys.exit(f"Only {len(cur)} logged rows; need at least {MIN_ROWS}.")

    rows = []
    for col in ref.columns:
        if pd.api.types.is_numeric_dtype(ref[col]):
            stat, p = ks_2samp(ref[col].dropna(), cur[col].dropna())
            test = "KS"
        else:
            r_raw = ref[col].fillna("missing").astype(str)
            c_raw = cur[col].fillna("missing").astype(str)
            freq = r_raw.value_counts(normalize=True)
            keep = set(freq[freq >= RARE_CUTOFF].index)
            r = r_raw.where(r_raw.isin(keep), "other").value_counts()
            c = c_raw.where(c_raw.isin(keep), "other").value_counts()
            table = pd.concat([r, c], axis=1).fillna(0)
            table.columns = ["ref", "cur"]
            stat, p, _, _ = chi2_contingency(table.T.values)
            test = "chi2"
        rows.append({"feature": col, "test": test,
                     "statistic": round(float(stat), 4),
                     "p_value": round(float(p), 6), "drifted": bool(p < ALPHA)})

    result = pd.DataFrame(rows).sort_values("p_value")
    share = float(result["drifted"].mean())
    print(result.to_string(index=False))
    print(f"\nrows compared: ref={len(ref)}, current={len(cur)}")
    print(f"drifted features: {int(result['drifted'].sum())}/{len(result)} ({share:.0%})")

    Path("reports").mkdir(exist_ok=True)
    json.dump({"drift_share": share, "dataset_drift": share > DRIFT_SHARE,
               "features": rows}, open("reports/drift.json", "w"), indent=2)

    if share > DRIFT_SHARE:
        print("DATASET DRIFT DETECTED")
        sys.exit(1)
    print("No dataset-level drift")


if __name__ == "__main__":
    main()
