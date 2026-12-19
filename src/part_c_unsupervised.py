from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("data")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


def main():
    lines = ["# Part C — Segmentation, Anomaly Detection & Recommendation\n"]

    # 1. Customer Segmentation (K-Means + PCA)
    cust = pd.read_csv(DATA / "customers.csv")
    feat_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X_cust = StandardScaler().fit_transform(cust[feat_cols])
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    cust["segment"] = km.fit_predict(X_cust)
    sil = silhouette_score(X_cust, cust["segment"])
    pca = PCA(n_components=2, random_state=42).fit(X_cust)
    lines.append(f"## Customer Segmentation\n- K-Means (k=3) Silhouette Score: {sil:.3f}")
    lines.append(f"- PCA 2-comp explained variance: {pca.explained_variance_ratio_.sum():.3f}")
    cust.to_csv(DATA / "customers_segmented.csv", index=False)

    # 2. Anomaly Detection (Isolation Forest)
    orders = pd.read_csv(DATA / "orders_clean.csv")
    truth = pd.read_csv(DATA / "anomaly_truth.csv")
    merged = orders.merge(truth, on="order_id", how="left")
    X_anom = StandardScaler().fit_transform(merged[["items", "order_value_inr", "distance_km"]])
    iso = IsolationForest(contamination=0.005, random_state=42)
    preds = (iso.fit_predict(X_anom) == -1).astype(int)
    p = precision_score(merged["anomaly_truth"], preds, zero_division=0)
    r = recall_score(merged["anomaly_truth"], preds, zero_division=0)
    lines.append(f"\n## Anomaly Detection\n- IsolationForest: Precision={p:.3f}, Recall={r:.3f}, Flagged={preds.sum()}")

    # 3. Item-Based Collaborative Filtering Recommender
    inter = pd.read_csv(DATA / "interactions.csv")
    mat = inter.pivot_table(index="user_id", columns="restaurant_id", values="rating", fill_value=0)
    sim = cosine_similarity(mat.T)
    sim_df = pd.DataFrame(sim, index=mat.columns, columns=mat.columns)

    sample_user = 1
    user_ratings = mat.loc[sample_user]
    unseen = user_ratings[user_ratings == 0].index
    scores = {rid: float(sim_df.loc[rid, user_ratings[user_ratings > 0].index].mean()) for rid in unseen}
    top5 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
    lines.append(f"\n## Restaurant Recommender\n- Top-5 restaurant IDs for user_id=1: {[r for r, _ in top5]}")

    (REPORTS / "part_c_unsupervised.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()