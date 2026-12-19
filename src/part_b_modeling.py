from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, roc_auc_score, f1_score
from xgboost import XGBRegressor, XGBClassifier

DATA = Path("data")
MODELS = Path("models")
REPORTS = Path("reports")
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

NUM_COLS = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr", "promo_used", "hour", "is_weekend", "is_peak_hour"]
CAT_COLS = ["city", "weather"]
# NOTE: refund_issued is intentionally excluded to prevent target leakage


class ETANet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def main():
    df = pd.read_csv(DATA / "orders_clean.csv")
    X = df[NUM_COLS + CAT_COLS]
    y_eta = df["delivery_time_min"]
    y_cancel = df["cancelled"]

    X_train, X_test, y_eta_tr, y_eta_te, y_can_tr, y_can_te = train_test_split(
        X, y_eta, y_cancel, test_size=0.2, random_state=42, stratify=y_cancel
    )

    lines = ["# Part B — Predictive Modeling Results\n", "## Stage 1: Delivery-Time Regression (ETA)"]
    # Ridge & XGBoost ETA
    eta_ridge = Pipeline([("pre", build_preprocessor()), ("model", Ridge())])
    eta_ridge.fit(X_train, y_eta_tr)
    pred_r = eta_ridge.predict(X_test)
    lines.append(f"- Ridge: MAE={mean_absolute_error(y_eta_te, pred_r):.3f}, RMSE={root_mean_squared_error(y_eta_te, pred_r):.3f}, R2={r2_score(y_eta_te, pred_r):.3f}")

    eta_xgb = Pipeline([("pre", build_preprocessor()), ("model", XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42))])
    eta_xgb.fit(X_train, y_eta_tr)
    pred_x = eta_xgb.predict(X_test)
    lines.append(f"- XGBoost: MAE={mean_absolute_error(y_eta_te, pred_x):.3f}, RMSE={root_mean_squared_error(y_eta_te, pred_x):.3f}, R2={r2_score(y_eta_te, pred_x):.3f}")
    joblib.dump(eta_xgb, MODELS / "eta_xgb.joblib")

    # Stage 2: Cancellation Risk Classifier
    lines.append("\n## Stage 2: Cancellation-Risk Classifier")
    can_lr = Pipeline([("pre", build_preprocessor()), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    can_lr.fit(X_train, y_can_tr)
    prob_lr = can_lr.predict_proba(X_test)[:, 1]
    lines.append(f"- LogisticRegression: ROC-AUC={roc_auc_score(y_can_te, prob_lr):.3f}, F1={f1_score(y_can_te, (prob_lr >= 0.5).astype(int)):.3f}")

    scale_pos = (y_can_tr == 0).sum() / max((y_can_tr == 1).sum(), 1)
    can_xgb = Pipeline([("pre", build_preprocessor()), ("model", XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, scale_pos_weight=scale_pos, random_state=42, eval_metric="logloss"))])
    can_xgb.fit(X_train, y_can_tr)
    prob_x = can_xgb.predict_proba(X_test)[:, 1]
    lines.append(f"- XGBoost: ROC-AUC={roc_auc_score(y_can_te, prob_x):.3f}, F1={f1_score(y_can_te, (prob_x >= 0.5).astype(int)):.3f}")
    joblib.dump(can_xgb, MODELS / "cancel_xgb.joblib")

    # Stage 3: PyTorch Neural Network Challenger (ETA)
    lines.append("\n## Stage 3: PyTorch Neural Network Challenger (ETA)")
    pre = build_preprocessor()
    X_tr_np = pre.fit_transform(X_train)
    X_te_np = pre.transform(X_test)
    if hasattr(X_tr_np, "toarray"):
        X_tr_np = X_tr_np.toarray()
        X_te_np = X_te_np.toarray()

    ds_tr = TensorDataset(torch.tensor(X_tr_np, dtype=torch.float32), torch.tensor(y_eta_tr.values, dtype=torch.float32))
    loader = DataLoader(ds_tr, batch_size=128, shuffle=True)

    torch.manual_seed(42)
    model = ETANet(X_tr_np.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(25):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_nn = model(torch.tensor(X_te_np, dtype=torch.float32)).numpy()

    lines.append(f"- PyTorch MLP: MAE={mean_absolute_error(y_eta_te, pred_nn):.3f}, RMSE={root_mean_squared_error(y_eta_te, pred_nn):.3f}, R2={r2_score(y_eta_te, pred_nn):.3f}")
    torch.save(model.state_dict(), MODELS / "eta_mlp.pt")
    joblib.dump(pre, MODELS / "nn_preprocessor.joblib")

    (REPORTS / "part_b_models.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()