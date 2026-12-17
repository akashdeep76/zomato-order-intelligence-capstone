# Part A — Data Foundation & Statistical Audit

## 1. Cleaning Step Log

| Step | Row Count | Rows Removed | Missing Cells (4 Audit Cols) |
| --- | --- | --- | --- |
| Raw load | 12400 | 0 | 1245 |
| Step 1: Drop exact duplicates | 12000 | 400 | 1200 |
| Step 2: Normalize city & weather NA | 12000 | 0 | 1440 |
| Step 3: Parse currency & timestamps | 12000 | 0 | 1440 |
| Step 4: Drop items==0 & distance_km<0 | 11960 | 40 | 1437 |

- Raw row count: 12400
- Cleaned row count: 11960
- Train / Test rows (80/20 stratified on cancelled, seed=42): 9568 / 2392
- Train-only IQR fences on order_value_inr: Q1=404.00, Q3=1066.00, IQR=662.00, lower=-589.00, upper=2059.00
- Outlier count (is_value_outlier==1): train=124, test=30
- Train-only imputation params: medians={'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}, weather_mode=clear

## 2. Relational Merge Integrity (Train Imputed)

- Merge with restaurants.csv: rows=9568, left_only=0, both=9568
- Merge with customers.csv: rows=9568, left_only=0, both=9568

## 3. Aggregations & Pure NumPy Parity Check

- Max absolute difference (Pandas vs. Pure NumPy across both tables): 1.07e-13

### 3a. Mean ETA, Order Count, and Cancellation Rate by City & Weather

| City | Weather | Order Count | Mean ETA (min) | Cancel Rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 1332 | 51.683 | 0.0593 |
| Bengaluru | heavy_rain | 140 | 65.616 | 0.1643 |
| Bengaluru | rain | 420 | 57.988 | 0.0524 |
| Delhi | clear | 1304 | 51.388 | 0.0521 |
| Delhi | heavy_rain | 149 | 64.714 | 0.1342 |
| Delhi | rain | 409 | 57.213 | 0.0465 |
| Hyderabad | clear | 1249 | 51.418 | 0.0568 |
| Hyderabad | heavy_rain | 119 | 65.839 | 0.1176 |
| Hyderabad | rain | 365 | 56.650 | 0.0630 |
| Mumbai | clear | 1502 | 51.495 | 0.0732 |
| Mumbai | heavy_rain | 186 | 64.611 | 0.1344 |
| Mumbai | rain | 431 | 58.150 | 0.0742 |
| Pune | clear | 1372 | 51.621 | 0.0510 |
| Pune | heavy_rain | 162 | 67.694 | 0.1605 |
| Pune | rain | 428 | 57.215 | 0.0561 |

### 3b. Per-City Percentage of Orders with Delivery Time > 60 min

| City | Order Count | Pct > 60 min |
| --- | --- | --- |
| Bengaluru | 1892 | 30.29% |
| Delhi | 1862 | 30.72% |
| Hyderabad | 1733 | 29.20% |
| Mumbai | 2119 | 30.11% |
| Pune | 1962 | 30.02% |

## 4. Distribution Skewness, Top Correlations & Data Quality (Train Only)

| Feature | Skewness (Raw) | Skewness (log1p) |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

### Top 3 Features Correlated with delivery_time_min (by |r|)

| Rank | Feature | Pearson r |
| --- | --- | --- |
| 1 | distance_km | 0.7820 |
| 2 | prep_time_min | 0.3703 |
| 3 | rider_load | 0.1915 |

### 4-Dimension Data Quality Assessment

| Dimension | Observed Evidence & Resolution |
| --- | --- |
| Accuracy | 25 orders had items=0 and 15 had distance_km=-1.0 (dropped in Step 4); 124 train extreme-basket orders flagged via train IQR (retained). |
| Completeness | Raw load had 1245 missing cells across 4 audit cols; rose by 240 in Step 2 (weather 'NA'->NaN); train-only median/mode imputation yielded 0 missing cells. |
| Consistency | Removed 400 exact duplicates; standardized 1,800 noisy city variants (e.g. 'Bangalore'->'Bengaluru'); parsed 1,200 'INR x,xxx' strings and 2,400 '%d/%m/%Y %H:%M' timestamps. |
| Timeliness | All 11,960 cleaned timestamps parsed cleanly with 0 NaT values within 2026-01-01 00:00 to 2026-04-30 23:59. |

## 5. Statistical Hypothesis Tests (Train Imputed, alpha = 0.05, seed = 42)

### Test 1: Delivery Time — Clear vs. Rain Weather
- Shapiro-Wilk (clear, n=500): W=0.9619, p=4.3140e-10
- Shapiro-Wilk (rain, n=500): W=0.9763, p=3.0709e-07
- Both normal at alpha=0.05: False -> Selected test: **Mann-Whitney U test**
- Mann-Whitney U test (clear n=6759 vs rain n=2053): stat=5216525.0000, p=3.2699e-65, reject_H0=True
- Type I Error (alpha): Concluding that clear and rain delivery times differ when their underlying distributions are actually identical.
- Type II Error (beta): Failing to detect a real difference in delivery times between clear and rain weather when one actually exists.

### Test 2: Delivery Time Across the 5 Cities
- Selected test (matching Test 1 normality): **Kruskal-Wallis H-test**
- Kruskal-Wallis H-test across ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune']: stat=2.9936, p=5.5890e-01, reject_H0=False

### Test 3: Chi-Square Test — payment_mode vs. cancelled
- chi2=182.2249, dof=3, p=2.9172e-39, reject_H0=True

**Observed Contingency Table (payment_mode x cancelled):**

| payment_mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Contingency Table (under independence):**

| payment_mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- Correlation vs. Causation: A significant chi-square association shows payment_mode and cancellation rates are statistically dependent, not that choosing a payment method directly causes cancellations (confounders such as order value, promos, or customer behavior may drive both).

### Test 4: 95% Confidence Interval for Mean delivery_time_min
- n=9568, xbar=53.9166, s=14.5575, 95% CI = [53.6249, 54.2083] min
- Interpretation: Across repeated random samples of this order population, 95% of intervals constructed this way capture the true mean delivery time, estimated here between 53.62 and 54.21 minutes.
