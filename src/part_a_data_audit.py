from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

DATA = Path("data")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


def clean_orders():
    df = pd.read_csv(DATA / "orders_dirty.csv")
    raw_rows = len(df)

    # Drop exact duplicates
    df = df.drop_duplicates().copy()
    dedup_rows = len(df)

    # Standardize timestamps (mixed ISO + DD-MM-YYYY HH:MM)
    df["order_time"] = pd.to_datetime(df["order_time"], format="mixed", dayfirst=True, errors="coerce")

    # Standardize city spelling
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

    # Clean currency strings in order_value_inr
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str).str.replace(" INR", "", regex=False).astype(float)
    )

    # Impute missing values & fix impossible values
    df["weather"] = df["weather"].fillna(df["weather"].mode()[0])
    df["prep_time_min"] = df["prep_time_min"].fillna(df["prep_time_min"].median())
    df.loc[df["items"] <= 0, "items"] = df.loc[df["items"] > 0, "items"].median()

    # Feature engineering
    df["hour"] = df["order_time"].dt.hour
    df["dayofweek"] = df["order_time"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_peak_hour"] = df["hour"].isin([12, 13, 14, 19, 20, 21, 22]).astype(int)

    df.to_csv(DATA / "orders_clean.csv", index=False)

    # Statistical audit: weather vs cancellation chi-square
    ct = pd.crosstab(df["weather"], df["cancelled"])
    chi2, p_val, _, _ = stats.chi2_contingency(ct)

    # Heavy rain vs clear delivery time t-test
    rain_dt = df.loc[df["weather"] == "heavy rain", "delivery_time_min"]
    clear_dt = df.loc[df["weather"] == "clear", "delivery_time_min"]
    t_stat, t_pval = stats.ttest_ind(rain_dt, clear_dt, equal_var=False)

    report = [
        "# Part A — Data Foundation & Statistical Audit",
        f"- Raw rows: {raw_rows}",
        f"- After deduplication: {dedup_rows}",
        f"- Remaining nulls: {int(df.isna().sum().sum())}",
        f"- Chi-square (weather vs cancelled): chi2={chi2:.2f}, p={p_val:.4e}",
        f"- Welch t-test (heavy rain vs clear ETA): t={t_stat:.2f}, p={t_pval:.4e}",
        f"- Mean ETA (heavy rain): {rain_dt.mean():.2f} min vs (clear): {clear_dt.mean():.2f} min",
    ]
    (REPORTS / "part_a_audit.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    clean_orders()