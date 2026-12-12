# Model card: ShipSafe late-delivery risk

| | |
|---|---|
| **Model name** | `shipsafe-late-delivery` (MLflow registry, alias `production`) |
| **Task** | Binary probability that a parcel will arrive late, computed at dispatch |
| **Owner** | Basim |
| **Algorithm** | `HistGradientBoostingClassifier` (depth 2, 200 iterations, lr 0.05, L2 5, hour categorical) wrapped in an MLflow pyfunc with its feature pipeline and driver history |
| **Baseline** | Logistic regression on hour (one-hot), driver rate, distance, rain |

## Intended use

Give the dispatch app a risk score per delivery so operations can warn customers or re-plan
before a parcel is late. Risk bands: low < 15%, medium 15–35%, high > 35%.

Not intended for: driver performance management (the driver rate is a smoothed historical signal,
not a judgement), or any decision outside Karachi deliveries.

## Training data

- `data/raw/deliveries.csv`: 9,000 deliveries, 1 May – 30 Oct 2026, local Karachi timestamps.
- Train 1 May – 14 Sep (6,707 rows), validation 15–30 Sep (764), test October (1,529).
- Data file SHA-256 and date ranges are recorded on every MLflow run and model version.
- Overall late rate in the training window: 23.4%.

## Features

| Feature | Definition |
|---|---|
| `hour` | Pickup hour in `Asia/Karachi` (categorical) |
| `distance_km`, `parcel_weight_kg`, `raining` | As sent by dispatch |
| `driver_late_rate` | `(late_before + 5 · p̄) / (n_before + 5)` using only the driver's deliveries strictly before this pickup; p̄ = training-window late rate |
| `driver_deliveries` | `n_before` |

## Evaluation

| Metric | Test (October) | Live (first week, 2–8 Nov) |
|---|---|---|
| AUC | 0.734 (95% CI ≈ 0.70–0.76) | 0.739 (95% CI 0.711–0.769) |
| Brier | 0.156 | 0.145 |
| Baseline AUC | 0.730 | – |
| Late rate in low band | ~9% | 8.3% |

The offline and live numbers agree to within 0.005. The original model's 0.837 was inflated by
leakage and a shuffled split; see `docs/diagnosis.md`.

## Known limits

- **New drivers** get the global rate until they have history; the first few deliveries are rated
  on hour, distance, weight and rain alone.
- **Rare hours** (00:00–05:00) have few training rows; predictions there are less reliable.
- **Season**: six months of data. Monsoon or Eid traffic patterns outside May–October are not
  represented. The drift monitor will flag the hour and rain distributions if they move.
- **Modest ceiling**: an honest AUC of ~0.73 means the model ranks a random late delivery above a
  random on-time one 73% of the time. It is useful for triage, not a guarantee.

## Operations

- Retrained weekly (Monday 02:00 PKT) or on a drift alert; never promoted unless it beats the
  current production model and the baseline on the same test deliveries.
- Monitored daily for feature drift (PSI), prediction drift, live AUC, calibration per band and
  unknown-driver share.
- Rollback: `make rollback` swaps `production` and `previous`.
