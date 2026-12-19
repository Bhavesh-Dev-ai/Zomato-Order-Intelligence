from pathlib import Path
import pandas as pd
from scipy.stats import ks_2samp

DATA = Path("data")
df = pd.read_csv(DATA / "orders_clean.csv")
ref = df.iloc[: len(df) // 2]
cur = df.iloc[len(df) // 2 :]

print("# Part E — KS Drift Report")
for col in ["distance_km", "prep_time_min", "order_value_inr", "delivery_time_min"]:
    stat, pval = ks_2samp(ref[col], cur[col])
    print(f"- {col}: KS={stat:.4f}, p={pval:.4f}, drift_detected={pval < 0.05}")