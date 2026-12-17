# Part C — Customer Intelligence Report

- Random seed: 42

## 1. Customer Segmentation (K-Means & PCA on data/customers.csv)

- Customers analyzed: 1800 | Standardized features: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`
- Selected optimal K (Silhouette + Dunn Index): **K = 3**

| K | Inertia | Silhouette Score | Dunn Index |
| --- | --- | --- | --- |
| 2 | 3587.04 | 0.5319 | 0.1740 |
| 3 | 900.64 | 0.7057 | 0.3342 |
| 4 | 811.79 | 0.4637 | 0.0108 |
| 5 | 741.75 | 0.2998 | 0.0138 |
| 6 | 702.15 | 0.2892 | 0.0282 |
| 7 | 667.21 | 0.2832 | 0.0282 |

### Cluster Sizes & Unscaled Mean Feature Profiles (K = 3)

| Cluster | Size | Share | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Business Persona |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 18.78% | 5.08 | 647.27 | 0.150 | 0.402 | Late-Night High Spenders |
| 1 | 842 | 46.78% | 3.06 | 280.62 | 0.101 | 0.054 | Casual Low-Frequency Diners |
| 2 | 620 | 34.44% | 9.01 | 421.31 | 0.451 | 0.097 | Frequent Promo Hunters |

### PCA Explained Variance & PC1/PC2 Loadings

| Component | Explained Variance Ratio | Cumulative Variance Ratio |
| --- | --- | --- |
| PC1 | 0.5341 (53.41%) | 0.5341 (53.41%) |
| PC2 | 0.4046 (40.46%) | 0.9387 (93.87%) |
| PC3 | 0.0337 (3.37%) | 0.9724 (97.24%) |
| PC4 | 0.0276 (2.76%) | 1.0000 (100.00%) |

| Feature | PC1 Loading | PC2 Loading |
| --- | --- | --- |
| monthly_orders | 0.5505 | -0.4175 |
| avg_order_value_inr | 0.5507 | 0.4267 |
| promo_share | 0.4816 | -0.5205 |
| late_night_share | 0.4021 | 0.6105 |

## 2. Anomaly Detection (Cleaned Orders vs. data/anomaly_truth.csv)

- Cleaned orders evaluated: 11960 | Injected ground-truth anomalies: 120

| Detector | Flagged | TP | FP | FN | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Z-score (z > 3.0) | 120 | 120 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| IQR (> Q3 + 1.5*IQR) | 156 | 120 | 36 | 0 | 0.7692 | 1.0000 | 0.8696 |
| IsolationForest (contam=0.01) | 120 | 120 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

- Assertion PASS: Isolation Forest F1 = 1.0000 (>= 0.90)

## 3. Item-Based Collaborative Filtering (data/interactions.csv)

- Train interactions: 15776 | Test interactions: 3918 | Users with held-out liked items (rating >= 4): 1165

| Model | Test RMSE | Test MAE |
| --- | --- | --- |
| Global-Mean Baseline | 1.1782 | 1.0016 |
| Item-Based CF (Cosine, k=20) | 0.7799 | 0.6234 |

| Ranking Metric (Held-Out Liked >= 4) | Score |
| --- | --- |
| Precision@5 | 0.0481 |
| Recall@5 | 0.2175 |
| HitRate@5 | 0.2386 |

### Sample Top-5 Restaurant Recommendations for 3 Users

- **User 1994** (train ratings=7, all train cuisines={'Biryani': 2, 'Chinese': 2, 'Desserts': 2, 'South Indian': 1}, liked >=4 cuisines={'Desserts': 2}):

| Rank | restaurant_id | Cuisine | Restaurant Rating | Predicted Score |
| --- | --- | --- | --- | --- |
| 1 | 66 | Pizza | 4.1 | 4.522 |
| 2 | 28 | Pizza | 4.7 | 4.392 |
| 3 | 13 | Pizza | 4.7 | 4.358 |
| 4 | 73 | Pizza | 4.5 | 4.329 |
| 5 | 72 | Desserts | 4.4 | 4.299 |

- **User 279** (train ratings=7, all train cuisines={'Desserts': 3, 'South Indian': 2, 'Pizza': 1, 'Biryani': 1}, liked >=4 cuisines={'Desserts': 3, 'Pizza': 1}):

| Rank | restaurant_id | Cuisine | Restaurant Rating | Predicted Score |
| --- | --- | --- | --- | --- |
| 1 | 32 | Pizza | 3.7 | 4.582 |
| 2 | 17 | Desserts | 3.7 | 4.514 |
| 3 | 23 | Pizza | 4.9 | 4.472 |
| 4 | 14 | Desserts | 4.2 | 4.460 |
| 5 | 65 | Desserts | 3.9 | 4.417 |

- **User 2342** (train ratings=4, all train cuisines={'Chinese': 1, 'South Indian': 1, 'Desserts': 1, 'North Indian': 1}, liked >=4 cuisines={'Chinese': 1}):

| Rank | restaurant_id | Cuisine | Restaurant Rating | Predicted Score |
| --- | --- | --- | --- | --- |
| 1 | 75 | Biryani | 4.0 | 4.199 |
| 2 | 76 | Chinese | 2.6 | 4.093 |
| 3 | 31 | Biryani | 4.2 | 4.061 |
| 4 | 59 | Biryani | 4.3 | 3.962 |
| 5 | 67 | Biryani | 4.9 | 3.961 |

