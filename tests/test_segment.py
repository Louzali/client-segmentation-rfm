import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import segment  # noqa: E402


def test_rfm_scores_and_rules():
    inv = pd.DataFrame({
        "client_id": ["a"] * 10 + ["b"] + ["c"] * 3 + ["d"] * 2 + ["e"],
        "invoice_date": ["2025-12-20"] * 10 + ["2023-01-01"] + ["2025-06-01"] * 3 + ["2025-11-01"] * 2 + ["2024-01-01"],
        "service": "PR", "amount": [1000] * 10 + [50_000] + [500] * 3 + [100] * 2 + [10],
    })
    r = segment.rfm(inv, "2025-12-31")
    assert r.loc["a", ["R", "F"]].tolist() == [5, 5]
    assert r.loc["a", "rfm_segment"] == "Champions"
    assert r.loc["b", "rfm_segment"] == "Big spenders at risk"
    assert r.R.between(1, 5).all() and r.M.between(1, 5).all()


def test_kmeans_picks_k_by_silhouette():
    clients, inv = segment.sample(n_clients=150)
    r = segment.rfm(inv, "2025-12-31")
    labels, k, scores = segment.kmeans_segments(r, k_range=range(2, 5))
    assert k == max(scores, key=scores.get)
    assert labels.nunique() == k and len(labels) == len(r)
