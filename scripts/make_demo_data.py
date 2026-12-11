"""Create a small synthetic customer-churn dataset for trying the harness.

    python scripts/make_demo_data.py            -> data/demo/train.csv, test.csv, test_labels.csv

The data mixes numeric, categorical, date and ID columns plus missing values,
so every part of intake gets exercised. test_labels.csv plays the role of the
hidden answers a benchmark grader would hold; the agent never sees it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20])
    region = rng.choice(["Jakarta", "Semarang", "Surabaya", "Bandung", "Medan"], n)
    payment = rng.choice(["e-wallet", "bank transfer", "credit card", "cash"], n)
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.normal(250_000, 80_000, n).clip(50_000), -3)
    calls = rng.poisson(1.5, n)
    signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")

    logit = (
        -1.0
        + 1.4 * (contract == "month-to-month")
        - 0.9 * (contract == "two-year")
        - 0.035 * tenure
        + 0.45 * calls
        + 0.000004 * (monthly - 250_000)
        + 0.5 * (payment == "cash")
    )
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "signup_date": signup.strftime("%Y-%m-%d"),
        "contract": contract,
        "region": region,
        "payment_method": payment,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "support_calls": calls,
        "churn": np.where(churn, "yes", "no"),
    })
    for col, frac in [("payment_method", 0.03), ("monthly_charges", 0.02)]:
        df.loc[rng.random(n) < frac, col] = np.nan
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=3000)
    p.add_argument("--out", default="data/demo")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = make(a.rows, a.seed)
    n_test = a.rows // 5
    train, test = df.iloc[n_test:], df.iloc[:n_test]
    train.to_csv(out / "train.csv", index=False)
    test.drop(columns=["churn"]).to_csv(out / "test.csv", index=False)
    test[["customer_id", "churn"]].to_csv(out / "test_labels.csv", index=False)
    print(f"wrote {len(train)} train rows and {len(test)} test rows to {out}/")


if __name__ == "__main__":
    main()
