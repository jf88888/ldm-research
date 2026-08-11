"""Download credit card fraud dataset, sample, and load into PostgreSQL.

Run:  python generate.py

Source: Kaggle kartik2112/fraud-detection (simulated credit card tx, 2019–2020).
1.3M rows → sampled to ~20K with fraud oversampling for better anomaly signal.
"""

import os
import sys
import pandas as pd
import numpy as np
from lib.db import get_conn, execute

SAMPLE_SIZE = 20_000
FRAUD_FRAC = 0.15  # target fraud % in sample (original is ~0.6%)
RANDOM_SEED = 42

CATEGORICAL_COLS = ["category", "gender", "state", "job", "day_of_week"]
NUMERIC_COLS = ["amt", "age", "hour_of_day"]
ALL_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def download():
    """Download via kagglehub, return path to train CSV."""
    cache_csv = "data/fraud_train.csv"

    if os.path.exists(cache_csv):
        print(f"✓ Using cached data: {cache_csv}")
        return cache_csv

    os.makedirs("data", exist_ok=True)

    try:
        import kagglehub
        print("↓ Downloading kartik2112/fraud-detection via kagglehub...")
        dl_path = kagglehub.dataset_download("kartik2112/fraud-detection")
        src = os.path.join(dl_path, "fraudTrain.csv")
        df = pd.read_csv(src)
        df.to_csv(cache_csv, index=False)
        print(f"✓ Cached {len(df):,} rows to {cache_csv}")
    except Exception as e:
        print(f"✗ Download failed: {e}")
        print("\n  Manual download:")
        print("  1. Go to https://www.kaggle.com/datasets/kartik2112/fraud-detection")
        print("  2. Download fraudTrain.csv → place in data/")
        sys.exit(1)

    return cache_csv


def sample(df: pd.DataFrame) -> pd.DataFrame:
    """Smart sample — oversample fraud cases so the anomaly signal is visible."""
    fraud = df[df["is_fraud"] == 1]
    normal = df[df["is_fraud"] == 0]

    n_fraud = min(int(SAMPLE_SIZE * FRAUD_FRAC), len(fraud))
    n_normal = SAMPLE_SIZE - n_fraud

    sampled_fraud = fraud.sample(n=n_fraud, random_state=RANDOM_SEED)
    sampled_normal = normal.sample(n=n_normal, random_state=RANDOM_SEED)

    return pd.concat([sampled_normal, sampled_fraud]).sample(frac=1, random_state=RANDOM_SEED)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Extract + clean columns for the transactions table."""
    out = pd.DataFrame()

    # Categoricals
    out["category"] = df["category"].fillna("unknown").str.lower().str.replace(" ", "_")
    out["gender"] = df["gender"].fillna("U").str.upper()
    out["state"] = df["state"].fillna("UNKNOWN").str.upper()
    out["job"] = df["job"].fillna("unknown").str.lower().str.replace(" ", "_").str.replace(",", "")
    # Bin rare jobs to "other"
    top_jobs = out["job"].value_counts().head(30).index.tolist()
    out["job"] = out["job"].apply(lambda x: x if x in top_jobs else "other")

    # Extract day name from trans_date_trans_time
    if "trans_date_trans_time" in df.columns:
        dates = pd.to_datetime(df["trans_date_trans_time"])
        out["day_of_week"] = dates.dt.day_name().str.lower()
    else:
        out["day_of_week"] = "monday"

    # Extract hour
    if "trans_date_trans_time" in df.columns:
        out["hour_of_day"] = dates.dt.hour
    else:
        out["hour_of_day"] = 12

    # Numerics
    out["amt"] = df["amt"].clip(lower=0).round(2)
    out["age"] = df["dob"].apply(_age_from_dob).clip(18, 100) if "dob" in df.columns else 35
    out["is_fraud"] = df["is_fraud"].astype(bool)
    out["merchant"] = df.get("merchant", "unknown")
    out["city"] = df.get("city", "unknown")

    out = out.dropna(subset=ALL_COLS)
    return out


def _age_from_dob(dob_str):
    try:
        dob = pd.to_datetime(dob_str)
        return int((pd.Timestamp("2020-01-01") - dob).days / 365.25)
    except Exception:
        return 35


def main():
    csv_path = download()
    raw = pd.read_csv(csv_path)
    print(f"  Raw rows: {len(raw):,}  |  fraud rate: {raw['is_fraud'].mean():.2%}")
    print(f"  Columns:   {list(raw.columns)}")

    df = sample(raw)
    print(f"  Sampled:   {len(df):,} rows  |  fraud rate: {df['is_fraud'].mean():.2%}")

    tx = prepare(df)
    print(f"  Prepared:  {len(tx):,} rows")
    print(f"  Categories: {dict(tx['category'].value_counts().head(8))}")
    print(f"  States:     {tx['state'].nunique()} unique")
    print(f"  Jobs:       {tx['job'].nunique()} unique")
    print(f"  Fraud:      {tx['is_fraud'].sum()} ({tx['is_fraud'].mean():.1%})")

    # Load into PG
    conn = get_conn()
    execute(conn, "TRUNCATE transactions RESTART IDENTITY CASCADE")
    execute(conn, "TRUNCATE embeddings RESTART IDENTITY CASCADE")

    cols = ALL_COLS + ["is_fraud", "merchant", "city"]
    placeholders = ", ".join(["%s"] * len(cols))
    sql = f"INSERT INTO transactions ({', '.join(cols)}) VALUES ({placeholders})"

    inserted = 0
    for _, row in tx.iterrows():
        vals = tuple(
            bool(row[c]) if c == "is_fraud" else row[c]
            for c in cols
        )
        execute(conn, sql, vals)
        inserted += 1

    conn.close()
    print(f"\n✓ Inserted {inserted} transactions into PostgreSQL.")
    print(f"  Run: python train.py")


if __name__ == "__main__":
    main()
