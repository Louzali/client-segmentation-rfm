"""Segment clients and write the segment report: python run.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import segment  # noqa: E402

DATA, OUT = Path("data"), Path("outputs")

ACTIONS = {
    "Champions": "Case studies, referrals, early access to new services",
    "Loyal": "Cross-sell services they have not used yet",
    "Big spenders at risk": "Account review call from a senior partner",
    "New / promising": "Onboarding sequence and a second-project offer",
    "Hibernating": "Low-cost reactivation campaign or deprioritise",
    "Needs attention": "Targeted content based on their sector",
}


def main() -> None:
    if not (DATA / "invoices.csv").exists():
        DATA.mkdir(exist_ok=True)
        clients, inv = segment.sample()
        clients.to_csv(DATA / "clients.csv", index=False)
        inv.to_csv(DATA / "invoices.csv", index=False)
    clients = pd.read_csv(DATA / "clients.csv").set_index("client_id")
    inv = pd.read_csv(DATA / "invoices.csv")

    r = segment.rfm(inv, "2025-12-31").join(clients)
    r["cluster"], k, scores = segment.kmeans_segments(r)
    rfm_prof = segment.profile(r, "rfm_segment")
    rfm_prof["recommended_action"] = rfm_prof.index.map(ACTIONS)
    cl_prof = segment.profile(r, "cluster")
    mix = pd.crosstab(r.rfm_segment, r.client_type, normalize="columns").round(3)

    OUT.mkdir(exist_ok=True)
    with pd.ExcelWriter(OUT / "client_segments.xlsx", engine="openpyxl") as xl:
        rfm_prof.to_excel(xl, sheet_name="RFM segments")
        cl_prof.to_excel(xl, sheet_name=f"K-means (k={k})")
        mix.to_excel(xl, sheet_name="Segment by client type")
        pd.Series(scores, name="silhouette").rename_axis("k").to_excel(xl, sheet_name="Choosing k")
        r.reset_index().to_excel(xl, sheet_name="Clients", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    rfm_prof.revenue_share.sort_values().plot.barh(ax=ax[0], color="#2F5597", title="Share of revenue by RFM segment")
    ax[0].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    for c in sorted(r.cluster.unique()):
        s = r[r.cluster == c]
        ax[1].scatter(s.recency_days, s.monetary, s=12, label=f"cluster {c}", alpha=0.7)
    ax[1].set_yscale("log"); ax[1].set_xlabel("Days since last invoice"); ax[1].set_ylabel("Revenue (log)")
    ax[1].set_title(f"K-means clusters (k={k}, chosen by silhouette)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "segments.png", dpi=130)

    print(rfm_prof[["clients", "avg_revenue", "revenue_share", "recommended_action"]].to_string())
    print(f"\nk-means: k={k}, silhouette={scores[k]:.3f}")


if __name__ == "__main__":
    main()
