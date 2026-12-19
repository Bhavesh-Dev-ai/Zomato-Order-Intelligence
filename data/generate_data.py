import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data")
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
CUISINES = ["North Indian", "South Indian", "Chinese", "Biryani", "Pizza", "Desserts"]

# 1. restaurants (80 rows)
R = 80
restaurants = pd.DataFrame({
    "restaurant_id": np.arange(1, R + 1),
    "city": rng.choice(CITIES, R),
    "cuisine": rng.choice(CUISINES, R),
    "avg_prep_min": np.round(np.clip(rng.normal(20, 6, R), 8, 40), 1),
    "avg_price_inr": np.round(np.clip(rng.normal(380, 120, R), 150, 850), 0),
})
restaurants.to_csv(OUT / "restaurants.csv", index=False)

# 2. customers (1000 rows, three latent segments)
C = 1000
seg = rng.choice([0, 1, 2], C, p=[0.45, 0.35, 0.20])
monthly_orders = np.where(
    seg == 0, rng.normal(2, 1, C),
    np.where(seg == 1, rng.normal(7, 2, C), rng.normal(15, 3, C))
)
avg_val = np.where(
    seg == 0, rng.normal(260, 60, C),
    np.where(seg == 1, rng.normal(420, 80, C), rng.normal(650, 110, C))
)
customers = pd.DataFrame({
    "customer_id": np.arange(1, C + 1),
    "city": rng.choice(CITIES, C),
    "monthly_orders": np.round(np.clip(monthly_orders, 1, 40), 0).astype(int),
    "avg_order_value_inr": np.round(np.clip(avg_val, 120, 1200), 0),
    "promo_share": np.clip(rng.normal(np.where(seg == 0, 0.45, np.where(seg == 1, 0.25, 0.12)), 0.12, C), 0, 1).round(2),
    "late_night_share": np.clip(rng.normal(np.where(seg == 2, 0.35, 0.12), 0.1, C), 0, 1).round(2),
})
customers.to_csv(OUT / "customers.csv", index=False)

# 3. orders (12,000 clean + 400 exact duplicates = 12,400 raw rows)
N = 12000
order_ids = np.arange(1, N + 1)
cust_ids = rng.integers(1, C + 1, N)
rest_ids = rng.integers(1, R + 1, N)
weather = rng.choice(["clear", "rain", "heavy rain", "hot"], N, p=[0.55, 0.25, 0.10, 0.10])
distance = np.round(np.clip(rng.gamma(2.2, 1.8, N), 0.4, 18.0), 2)
rest_lookup = restaurants.set_index("restaurant_id")
prep = np.round(np.clip(rest_lookup.loc[rest_ids, "avg_prep_min"].values + rng.normal(0, 4, N), 6, 60), 1)
items = rng.integers(1, 7, N)
order_val = np.round((items * rng.normal(180, 50, N)).clip(80, 4000), 0)
rider_load = rng.integers(0, 4, N)
promo_used = rng.integers(0, 2, N)

logit = -2.2 + 0.12 * distance + 0.65 * (weather == "heavy rain") + 0.35 * (weather == "rain") + 0.4 * (rider_load >= 2)
prob_cancel = 1 / (1 + np.exp(-logit))
cancelled = rng.binomial(1, prob_cancel)

delivery_min = np.round(
    np.clip(prep + 3.2 * distance + 4.5 * rider_load + np.where(weather == "heavy rain", 12, 0) + rng.normal(0, 4, N), 10, 120),
    1
)

ts_start = pd.Timestamp("2026-01-01")
order_times = [ts_start + pd.Timedelta(minutes=int(m)) for m in rng.integers(0, 90 * 24 * 60, N)]

orders = pd.DataFrame({
    "order_id": order_ids,
    "customer_id": cust_ids,
    "restaurant_id": rest_ids,
    "order_time": order_times,
    "city": rest_lookup.loc[rest_ids, "city"].values,
    "weather": weather,
    "distance_km": distance,
    "prep_time_min": prep,
    "rider_load": rider_load,
    "items": items,
    "order_value_inr": order_val,
    "promo_used": promo_used,
    "delivery_time_min": delivery_min,
    "cancelled": cancelled,
    "refund_issued": np.where(cancelled == 1, rng.binomial(1, 0.85, N), 0),  # intentional leakage column
})

# Inject 45 anomalies
anom_idx = rng.choice(N, 45, replace=False)
orders.loc[anom_idx, "items"] = rng.integers(25, 45, 45)
orders.loc[anom_idx, "order_value_inr"] = rng.integers(9000, 22000, 45)
orders["anomaly_truth"] = 0
orders.loc[anom_idx, "anomaly_truth"] = 1
orders[["order_id", "anomaly_truth"]].to_csv(OUT / "anomaly_truth.csv", index=False)
orders = orders.drop(columns=["anomaly_truth"])

# Inject dirtiness
dirty = orders.copy()
dirty["order_time"] = dirty["order_time"].astype(str)
iso_mask = rng.random(N) < 0.5
dirty.loc[~iso_mask, "order_time"] = pd.to_datetime(dirty.loc[~iso_mask, "order_time"]).dt.strftime("%d-%m-%Y %H:%M")

bang_mask = (dirty["city"] == "Bengaluru") & (rng.random(N) < 0.25)
dirty.loc[bang_mask, "city"] = "Bangalore"

dirty.loc[rng.random(N) < 0.03, "weather"] = np.nan
dirty.loc[rng.random(N) < 0.04, "order_value_inr"] = dirty["order_value_inr"].astype(str) + " INR"
dirty.loc[rng.random(N) < 0.02, "prep_time_min"] = np.nan
dirty.loc[rng.random(N) < 0.01, "items"] = -1

dups = dirty.sample(400, random_state=42)
dirty = pd.concat([dirty, dups], ignore_index=True)
dirty.to_csv(OUT / "orders_dirty.csv", index=False)

# 4. interactions
grp = rng.integers(0, 4, C)
rows = []
for u in range(1, C + 1):
    rated = rng.choice(np.arange(1, R + 1), size=rng.integers(5, 16), replace=False)
    for r_id in rated:
        rating = int(np.clip(np.round(3.5 + 0.5 * (grp[u - 1] == (r_id % 4)) + rng.normal(0, 0.8)), 1, 5))
        rows.append((u, r_id, rating))
pd.DataFrame(rows, columns=["user_id", "restaurant_id", "rating"]).to_csv(OUT / "interactions.csv", index=False)

# 5. support tickets (240 rows)
CATEGORIES = {
    "delivery_delay": ["My order is very late", "rider has not reached yet", "food arrived after an hour"],
    "refund_request": ["Please refund my cancelled order", "want my money back", "refund not received yet"],
    "wrong_item": ["I received the wrong dish", "missing item from my bag", "ordered veg got non veg"],
    "payment_failure": ["money was deducted but order failed", "payment failed twice on UPI", "charged two times"],
    "food_quality": ["food was cold and stale", "taste was very bad", "packaging was leaked"],
    "account": ["cannot log in to my account", "want to delete my account", "change my phone number"],
}
ticket_rows = []
for i in range(1, 241):
    cat = rng.choice(list(CATEGORIES.keys()))
    txt = rng.choice(CATEGORIES[cat]) + " " + rng.choice(["", "this is the third time", "urgent", "order placed yesterday"])
    ticket_rows.append((i, txt.strip(), cat))
pd.DataFrame(ticket_rows, columns=["ticket_id", "text", "category"]).to_csv(OUT / "tickets.csv", index=False)

# 6. help_center.json (18 policy docs)
POLICY_DOCS = [
    {"id": "doc_01", "topic": "cancellation", "text": "Orders can be cancelled for free within 60 seconds of placing the order before the restaurant accepts it."},
    {"id": "doc_02", "topic": "cancellation", "text": "Once the restaurant starts preparing the food, cancelling incurs a 100% cancellation fee to cover preparation costs."},
    {"id": "doc_03", "topic": "refunds", "text": "Approved refunds to UPI or credit cards take 3 to 5 business days to reflect in your bank statement."},
    {"id": "doc_04", "topic": "refunds", "text": "Refunds to Zomato Credits are processed instantly upon approval."},
    {"id": "doc_05", "topic": "delivery_delay", "text": "During heavy rain or peak hours, delivery times may increase by 15 to 25 minutes for rider safety."},
    {"id": "doc_06", "topic": "delivery_delay", "text": "If an order is delayed beyond 45 minutes past the initial ETA, customers may receive a delay coupon via support."},
    {"id": "doc_07", "topic": "wrong_item", "text": "Report missing or wrong items within 24 hours with a clear photo of the food and bill for resolution."},
    {"id": "doc_08", "topic": "payment_failure", "text": "If money is deducted on a failed UPI payment, it is automatically reversed within 48 hours."},
    {"id": "doc_09", "topic": "food_quality", "text": "Cold or spoiled food complaints should be raised within 2 hours of delivery with supporting photos."},
    {"id": "doc_10", "topic": "account", "text": "Phone number updates require OTP verification on both the old and new mobile numbers."},
    {"id": "doc_11", "topic": "account", "text": "Account deletion requests are processed within 7 business days and cannot be undone."},
    {"id": "doc_12", "topic": "promo", "text": "Only one promo code can be applied per order and promos cannot be combined with Gold free delivery in some tiers."},
    {"id": "doc_13", "topic": "packaging", "text": "Leaked or damaged packaging qualifies for a partial or full refund depending on photo verification."},
    {"id": "doc_14", "topic": "tipping", "text": "100% of customer tips go directly to the delivery partner with zero platform commission."},
    {"id": "doc_15", "topic": "support", "text": "Live chat support is available 24/7 inside the Help section of the app."},
    {"id": "doc_16", "topic": "safety", "text": "Tamper-evident seals should be intact upon delivery; refuse damaged sealed bags and report immediately."},
    {"id": "doc_17", "topic": "gold", "text": "Membership benefits include free delivery on eligible restaurants above the minimum order value."},
    {"id": "doc_18", "topic": "fraud", "text": "Repeated unverified refund claims may lead to account review and temporary restriction of instant refunds."},
]
(OUT / "help_center.json").write_text(json.dumps(POLICY_DOCS, indent=2))

# 7. qa_eval.json (16 evaluation questions)
QA_EVAL = [
    {"q": "How long do UPI refunds take?", "expected_doc": "doc_03"},
    {"q": "Can I cancel within 60 seconds for free?", "expected_doc": "doc_01"},
    {"q": "What happens if I cancel after food preparation starts?", "expected_doc": "doc_02"},
    {"q": "How fast are Zomato Credits refunded?", "expected_doc": "doc_04"},
    {"q": "Why is my delivery delayed in heavy rain?", "expected_doc": "doc_05"},
    {"q": "When do I get a delay coupon?", "expected_doc": "doc_06"},
    {"q": "How soon must I report a wrong item?", "expected_doc": "doc_07"},
    {"q": "Money deducted on failed UPI payment?", "expected_doc": "doc_08"},
    {"q": "How to report cold food?", "expected_doc": "doc_09"},
    {"q": "How do I change my phone number?", "expected_doc": "doc_10"},
    {"q": "How long does account deletion take?", "expected_doc": "doc_11"},
    {"q": "Can I stack two promo codes?", "expected_doc": "doc_12"},
    {"q": "What if my packaging leaked?", "expected_doc": "doc_13"},
    {"q": "Do delivery partners get 100% of tips?", "expected_doc": "doc_14"},
    {"q": "Is live chat available 24/7?", "expected_doc": "doc_15"},
    {"q": "What is the CEO's personal phone number?", "expected_doc": "ABSTAIN"},
]
(OUT / "qa_eval.json").write_text(json.dumps(QA_EVAL, indent=2))

print("Generated all synthetic datasets in ./data/")