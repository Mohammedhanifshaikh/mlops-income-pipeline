import argparse
import datetime
import json
import sys
from pathlib import Path

import yaml

METRIC = "roc_auc"
MIN_GAIN = 0.002    # candidate must beat the champion by this much to be promoted
TOLERANCE = 0.005   # --check: how far below the champion CI allows before failing
CHAMPION = Path("champion.json")


def save_champion(metrics, params):
    record = {
        "promoted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "params": params,
    }
    CHAMPION.write_text(json.dumps(record, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="only verify the candidate is not worse than the champion")
    args = ap.parse_args()

    cand = json.load(open("metrics.json"))
    params = yaml.safe_load(open("params.yaml"))["train"]

    if not CHAMPION.exists():
        if args.check:
            print("No champion yet, nothing to compare against")
            return
        save_champion(cand, params)
        print(f"PROMOTED: no champion existed, saved {METRIC}={cand[METRIC]}")
        return

    champ = json.load(open(CHAMPION))
    old, new = champ["metrics"][METRIC], cand[METRIC]
    print(f"champion {METRIC}={old}  candidate {METRIC}={new}  diff={new - old:+.4f}")

    if args.check:
        if new < old - TOLERANCE:
            sys.exit(f"FAILED: candidate is more than {TOLERANCE} below the champion")
        print("OK: candidate is not worse than the champion")
        return

    if new >= old + MIN_GAIN:
        save_champion(cand, params)
        print("PROMOTED: candidate is better")
    else:
        print("REJECTED: candidate is not better by the required margin")
        sys.exit(1)


if __name__ == "__main__":
    main()
