# Errata: Reconciliation Notes for `docs/results_v4_addendum.md`

This file records minor numerical and server-count reconciliation details for [`docs/results_v4_addendum.md`](results_v4_addendum.md) without editing the addendum itself.

1. **`4.88°C` vs `4.9697°C` (Cluster 2 Cross-Cluster Zero-Shot MAE):**
   - `4.9697°C` (`~4.97°C`, row 1 of the Section 2 reconciliation table) is the pooled row-weighted Split A MAE across `59` qualifying C2 servers (`215,984` rows) using the v2 early-stopped Cluster 1 planning model (`feature_set="v3"` baseline features in the addendum script).
   - `4.88°C` (quoted in Section 2's prose bullet) came from the earlier v2 run that used the shorter v2 feature set (`lags=[1, 2, 6]` without the extended v3 rolling features) on chronological Split A.

2. **`53` vs `59` Qualifying Cluster 2 Servers:**
   - `53` is the stricter Phase-1 quality-gate count when requiring `< 20%` missingness across *all* modeling columns simultaneously (`docs/decisions.md`, 2026-11-08).
   - `59` is the qualifying C2 server count (`qh2-rcc201`–`rcc262` excluding broken thermal sensors and incomplete series) that has valid `S2` shared planning features on Split A (`215,984` rows), matching the reconciliation table (`N = 59` Split A vs `N = 12` strict Split C post-`174 h` held-out servers).
