"""RFM scoring and k-means segmentation of B2B clients."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_RULES = [
    # (name, condition on R, F, M scores 1-5)
    ("Champions", lambda r, f, m: (r >= 4) & (f >= 4)),
    ("Loyal", lambda r, f, m: (r >= 3) & (f >= 3)),
    ("Big spenders at risk", lambda r, f, m: (r <= 2) & (m >= 4)),
    ("New / promising", lambda r, f, m: (r >= 4) & (f <= 2)),
    ("Hibernating", lambda r, f, m: (r <= 2) & (f <= 2)),
]


def sample(n_clients: int = 450, seed: int = 31) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    types = ["Architecture firm", "Developer", "Interior design studio", "Contractor", "Brand / manufacturer"]
    clients = pd.DataFrame({
        "client_id": [f"C{i:04d}" for i in range(1, n_clients + 1)],
        "client_type": rng.choice(types, n_clients, p=[0.35, 0.15, 0.25, 0.15, 0.1]),
        "region": rng.choice(["Dubai", "Abu Dhabi", "Riyadh", "Mumbai", "Kolkata"], n_clients),
    })
    activity = rng.choice([0.3, 1.2, 4.0], n_clients, p=[0.4, 0.4, 0.2])   # engagements per quarter
    size = {"Architecture firm": 6_000, "Developer": 25_000, "Interior design studio": 3_500,
            "Contractor": 9_000, "Brand / manufacturer": 15_000}
    rows = []
    for c, a, t in zip(clients.client_id, activity, clients.client_type):
        n = rng.poisson(a * 8) + 1
        last_active = pd.Timestamp("2025-12-31") - pd.Timedelta(days=int(rng.exponential(120 / a)))
        for _ in range(n):
            d = last_active - pd.Timedelta(days=int(rng.uniform(0, 720)))
            rows.append({"client_id": c, "invoice_date": max(d, pd.Timestamp("2024-01-01")),
                         "service": rng.choice(["Brand strategy", "PR", "Digital marketing", "Content", "Media"]),
                         "amount": round(float(rng.gamma(2, size[t] / 2)), 2)})
    return clients, pd.DataFrame(rows)


def rfm(invoices: pd.DataFrame, as_of: str) -> pd.DataFrame:
    ref = pd.Timestamp(as_of)
    g = invoices.groupby("client_id")
    out = pd.DataFrame({
        "recency_days": (ref - pd.to_datetime(g.invoice_date.max())).dt.days,
        "frequency": g.size(),
        "monetary": g.amount.sum().round(2),
        "services_used": g.service.nunique(),
    })
    # quintile scores; rank first so ties don't break qcut
    out["R"] = pd.qcut(out.recency_days.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["F"] = pd.qcut(out.frequency.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M"] = pd.qcut(out.monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["rfm_segment"] = "Needs attention"
    for name, rule in reversed(SEGMENT_RULES):     # first rule in the list wins
        out.loc[rule(out.R, out.F, out.M), "rfm_segment"] = name
    return out


def kmeans_segments(features: pd.DataFrame, k_range=range(2, 8), seed: int = 0) -> tuple[pd.Series, int, dict]:
    X = features[["recency_days", "frequency", "monetary", "services_used"]].copy()
    X[["frequency", "monetary"]] = np.log1p(X[["frequency", "monetary"]])
    Xs = StandardScaler().fit_transform(X)
    scores = {k: silhouette_score(Xs, KMeans(k, n_init=10, random_state=seed).fit_predict(Xs)) for k in k_range}
    best = max(scores, key=scores.get)
    labels = KMeans(best, n_init=10, random_state=seed).fit_predict(Xs)
    return pd.Series(labels, index=features.index, name="cluster"), best, scores


def profile(df: pd.DataFrame, by: str) -> pd.DataFrame:
    p = df.groupby(by).agg(clients=("frequency", "size"), avg_recency_days=("recency_days", "mean"),
                           avg_invoices=("frequency", "mean"), avg_revenue=("monetary", "mean"),
                           total_revenue=("monetary", "sum"))
    p["revenue_share"] = p.total_revenue / p.total_revenue.sum()
    return p.round(2).sort_values("total_revenue", ascending=False)
