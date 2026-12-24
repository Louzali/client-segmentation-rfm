# Client Segmentation (RFM + K-means)

Segments the client base of a B2B marketing consultancy (architecture firms, developers, interior design studios, contractors, manufacturers) from invoice history, so business development and marketing can treat each group differently.

## Method

1. **RFM features** per client: recency (days since last invoice), frequency (invoices), monetary (total revenue), plus the number of distinct services used.
2. **RFM scores**: quintiles from 1 to 5 for each dimension, mapped to business segments with explicit rules: Champions, Loyal, Big spenders at risk, New / promising, Hibernating, Needs attention. Each segment gets a recommended action.
3. **K-means** on log-transformed, standardised features as a data-driven cross-check; the number of clusters is chosen by silhouette score.
4. **Profiles**: size, average recency, invoices and revenue per segment, revenue share, and the segment mix by client type.

## Run it

```bash
pip install -r requirements.txt
python run.py      # sample clients and invoices in data/ on first run
pytest -q
```

Outputs: `outputs/client_segments.xlsx` (segment profiles with actions, k-means profiles, segment by client type, silhouette scores, client-level table) and `outputs/segments.png`.

## Stack

Python, pandas, scikit-learn (KMeans, StandardScaler, silhouette score), matplotlib, Excel, pytest
