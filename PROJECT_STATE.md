# Cherry Blossom Project: Current State
Updated: 2026-10-28

## Goal
Predict Somei-Yoshino bloom day-of-year from daily temperatures (82 JMA stations, 1953-2020). Try to match literature values in document `1-s2.0-S1574954122002850-main.pdf`
Two tracks, reported separately: retrospective (full-year temps) and forecast (cutoff_doy=60).
All progress thusfar on ANN, but want to attempt gradient boosted decision trees (GBDT) and random forest (RF) models later 

## Data
- `target_df_20261021.csv`: contains, year, flower date 
- `merged_cleaned_df_20261021.csv`: 4,814 rows, columns: station, year, 365 temps (`0.0`..`364.0`, Jan 1 = `0.0`), `flower_date`
- Split: train_test_split, random_state=42, 60/20/20 (2888/963/963). Test set is untouched.
- `station_coords.csv`: lat/lon per station, matched via NOAA ISD (USAF = "47" + obs_ID + "0"), all 82 matched
- OPEN: target is probably full blossom (range matches the paper's full-blossom set), not first flowering. Unconfirmed.
- `x_cleaned_cherryblossoms.csv`: input derived from 'target_df_20261021.csv'
- `y_cleaned_cherryblossoms.csv`: target derived from 'merged_cleaned_df_20261021.csv'

## Results (validation MAE in days)
| Track | Model | Conditions | MAE |
|---|---|---|---|
| Full-year | ANN (64,64), alpha 100 | temp only, 5-seed mean | 1.886 |
| Full-year | same | temp+station, 5-seed mean | 1.605 |
| Full-year | same | temp+station+year, 5-seed mean | 1.597 |
| Cutoff 60 | station-mean baseline | no weather | 3.817 |
| Cutoff 60 | Linear | temp+station | 3.451 |
| Cutoff 60 | ANN (64,64), alpha 100 | temp+station, seed 42 | 2.944 |
| Cutoff 60 | ANN (64,64), alpha 10 | temp+station, seed 42 only | 2.485 (NOT confirmed over seeds) |

## Decisions
- Station is one-hot encoded. It improves MAE by about 0.28 days. Year adds nothing detectable (0.008), so it is excluded.
- Alpha around 100 mattered far more than per-column vs global scaling.

## Known problems / unverified
- Cutoff-60 grid winners are single-seed. Seed confirmation is pending.
- Tail errors only measured on the full-year model.
- The paper's MAE is in z-units. Converted by multiplying by the target SD (11.0 days), about 1.7-1.9 days.

## Do not trust
- Old 60-run grid and its top-10 table (the function had no alpha argument then)
- Linear Regression 2.775 (old 4,921-row split)

## Next steps
1. 5-seed confirmation of the cutoff-60 candidates
2. Tail analysis on the winner
3. Optuna on the cutoff-60 track
4. GBDT
5. RF