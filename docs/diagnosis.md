# Diagnosis: great offline, wrong in production

The first late-delivery model scored an offline AUC of **0.837**, was promoted automatically by
the rule "AUC ≥ 0.80", and after one week live had an AUC of **0.549**. Nothing crashed. Of the
725 deliveries it marked low risk, 18.5% were late, against 20.9% overall. The label meant nothing.

This document explains why, with a number for each cause, and what changed.

## The original code in one paragraph

`features.py` computed `driver_late_rate` as the mean of `late` over *all* of a driver's deliveries,
including the one being predicted. `train.py` used `train_test_split` (shuffled) and promoted on a
fixed threshold. `serve.py` rebuilt the features by hand: it took `.hour` from the UTC timestamp,
looked the driver up in a `driver_stats.csv` snapshot, and gave unknown drivers a rate of 0.0.

## Three root causes

| # | Cause | Effect on offline score | Effect on live score |
|---|---|---|---|
| 1 | **Target leakage.** Each delivery's own outcome was in its own `driver_late_rate`. The median driver has 7 deliveries, so one late delivery moves their rate by about 0.14. The model learned to read the label back. | Far too high | None directly (serving used a snapshot) |
| 2 | **Shuffled split.** May and October were mixed, so the test set contained the same drivers and periods the model trained on, and "future" rows informed the driver rates of "past" test rows. | Too high | None directly |
| 3 | **Training–serving skew.** Training used Karachi local hours; serving used UTC hours (5 h behind). Rush-hour pickups (late rate ≈ 0.40 at 08–09 and 17–19) were scored as quiet mid-day ones (≈ 0.13). Unknown drivers were rated 0.0, "never late". | None | Far too low |

Causes 1 and 2 push the offline number **up**. Cause 3 pushes the live number **down**. Neither
side was wrong on its own terms; they were measuring different things.

## Each bug with a number

Produced by `python scripts/diagnose.py`, which retrains the original approach with each bug
switched on or off and scores the real first live week through the matching serving path.

| Variant | Offline AUC | Live AUC | Gap | Late rate in "low risk" |
|---|---|---|---|---|
| Original (leak + shuffle + UTC bug) | 0.837 | 0.549 | +0.288 | 18.5% |
| Fix UTC only | 0.837 | 0.622 | +0.214 | 15.1% |
| Fix leak only | 0.721 | 0.546 | +0.175 | 18.5% |
| Fix shuffle only (time split) | 0.841 | 0.567 | +0.274 | 17.1% |
| Fix leak + shuffle (UTC bug remains) | 0.710 | 0.550 | +0.159 | 17.5% |
| **All fixed** | **0.710** | **0.711** | **−0.001** | **9.6%** |

Reading the table:

- Removing the leak alone drops the offline score from 0.837 to 0.721. That is the size of the lie.
- Fixing the time split alone does nothing while the leak remains, because the leaked feature
  dominates whatever split you use.
- Fixing the timezone alone lifts live AUC from 0.55 to 0.62: the model was good at reading the
  leaked feature and bad at everything else, so even with correct hours it stays weak live.
- Only with all three fixed do offline and live agree.

The production ShipSafe model adds hour-as-categorical and a `driver_deliveries` feature and
reaches **0.734 offline / 0.739 live** (gap 0.005). Its low-risk band has an 8.3% late rate on the
live week.

## What changed

| Problem | Fix | Where |
|---|---|---|
| Two feature implementations | One `build_features()` used by training, the gate, the API and the dashboard. The model ships its own feature code (MLflow pyfunc). | `src/shipsafe/features.py`, `model.py` |
| Own outcome in own feature | Driver rate uses only deliveries **strictly before** pickup (`merge_asof`, `allow_exact_matches=False`), smoothed toward the global rate with k = 5. | `features.py::DriverHistory.prior_counts` |
| UTC vs local | Every timestamp is converted to `Asia/Karachi` before taking the hour, from either column. | `features.py::to_local_pickup` |
| Unknown driver = 0.0 | No history → global late rate. | `features.py::smoothed_rate` |
| Shuffled split | Train May–14 Sep, validate 15–30 Sep, test October. Asserted chronological. | `split.py` |
| Fixed 0.80 threshold | Must beat the baseline and, if one exists, beat production by ≥ 0.005 AUC on the same test deliveries with Brier not worse. Decision tagged on run and version; loser keeps `previous` alias for rollback. | `promote.py` |
| No provenance | Every run logs train/valid/test date ranges, data SHA-256, row counts, git commit, params, bootstrap CI. | `train.py` |
| Silent failure | Daily monitor: PSI per feature (hour drift ⇒ timezone alert), prediction drift, live AUC vs test AUC, calibration per band, unknown-driver share. | `monitor.py` |
| Tests that passed anyway | 53 tests: parity, timezone, leakage, point-in-time, split, validation, gate accept/refuse, rollback, API contract, drift detection, offline-vs-live agreement. | `tests/` |

## Two sentences for the operations manager

The first model was partly shown each driver's real outcome while being tested, and was tested on
dates it had already learned from, so its score was too high. Live, it also got pickup times five
hours off, so its rush-hour patterns pointed at the wrong hours.
