"""Random forest benchmark with an in-memory demonstration mode."""
import argparse
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "real_network_detailed_results.csv"


def demo_data():
    """Generate the original 200 illustrative rows without changing global RNG state."""
    rng = np.random.RandomState(42)
    rows = []
    for network in ("facebook", "anybeat", "googleplus", "s_opinion"):
        for _ in range(50):
            pos, rate, psi = rng.rand(3)
            target = 0.5 * pos + 0.3 * rate + 0.1 * psi + rng.normal(0, 0.1)
            rows.append((network, pos, rate, psi, target))
    return pd.DataFrame(rows, columns=["net_type", "hpos", "hrate", "psi", "cum_I_ratio"])


def load_data(path, demo=False):
    if not demo:
        try:
            data = pd.read_csv(path)
        except FileNotFoundError:
            print(f"Missing file: {path}. Switching to synthetic demo data.")
        else:
            print(f"[CSV] {path} ({len(data):,} rows)")
            return data, "CSV"
    print("[SYNTHETIC DEMO] 200 generated rows. Scores illustrate the workflow only.")
    return demo_data(), "SYNTHETIC DEMO"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to a results CSV")
    source.add_argument("--demo", action="store_true", help="Use generated examples")
    args = parser.parse_args()
    data, label = load_data(args.data, args.demo)
    for network, rows in data.groupby("net_type"):
        scores = cross_validate(
            RandomForestRegressor(n_estimators=100, random_state=42),
            rows[["hpos", "hrate", "psi"]], rows["cum_I_ratio"],
            cv=KFold(5, shuffle=True, random_state=42),
            scoring=["neg_mean_squared_error", "r2"], error_score="raise")
        print(f"[{label}]", network, len(rows), "CV MSE", -scores["test_neg_mean_squared_error"].mean(),
              "CV R2", scores["test_r2"].mean())
