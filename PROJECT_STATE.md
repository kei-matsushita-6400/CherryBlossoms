# Cherry Blossom Project: Current State
Updated: 2026-12-10

## CRITICAL: how days are counted (found 2026-10-29)
- **Temperature day 0 is June 1 of the PREVIOUS year, not Jan 1.** Column `0.0` = June 1 (year-1), `364.0` = May 31 (year). Leap days removed. Source: `data/RAW DATA/data_description.md`, and the data agrees (coldest column = 246, about Feb 2; warmest = 62, about Aug 2).
- Key indices: Jan 1 = day 214, **Mar 1 = day 273**, earliest bloom (DOY 79, Mar 20) = day 292. Conversion: temperature day = calendar DOY + 213 (non-leap years).
- `flower_date` is a calendar DOY (Jan 1 = 1). `cutoff_doy` is NOT a calendar DOY: it is the number of days kept, counted from June 1.
- So **every old "cutoff 60" result used June 1 – July 30 of the previous year** (summer only), not "up to Mar 1". Still a valid forecast, but ~8 months ahead and without any winter or spring temperatures.
- **New forecast cutoff: `cutoff_doy=273`** keeps days 0–272 = June 1 – Feb 28. The prediction is made on Mar 1, 19 days before the earliest bloom in the data.
- **The target is FULL BLOOM, confirmed.** `flower_date` equals `somei_full_2020_en_station_names.csv` in 4,814 of 4,814 rows, and equals the first-flowering file (`somei_open`) in 0 rows.

## Handoff: notebook 03 → notebook 04 (2026-12-10)

**What notebook 03 achieved**
1. One traceable starting table (`merged_cleaned_coords_20261029.csv` + `.meta.json`) and a provenance system: every result row records date, commit, dirty flag, data file, split, track, settings, seed.
2. Found and fixed the day-count error (day 0 = June 1 of the previous year), which defined the forecast track: cutoff 273 (Jun 1–Feb 28).
3. Found the big levers: weather vs no weather (station-mean baseline 3.82 → ~2.2 days), L2 alpha (α1 → α30–100 is worth ~1.5–2 days), station one-hot (~0.30 days; not used in v1). Year and architecture: no detectable effect.
4. Architecture × alpha grids (5 architectures × 6 alphas × 5 seeds) for temp and temp+station; all cutoff-273 results reproduced exactly from a clean commit (section 14).
5. Re-split robustness check (section 15): 1-layer and 3-layer nets tied over 5 train/val splits; one-SE rule picks the 1-layer net.

**The frozen v1 model:** MLPRegressor, hidden_layer_sizes=(128,), alpha=30, features `temp`, cutoff_doy=273 (Jun 1–Feb 28), normalization `per_column_zscore`, learning_rate_init=0.0005, max_iter=1000, relu. Validation MAE 2.225 ± 0.025 days (seeds 0-4, split rs=42); 2.317 averaged over 5 other train/val splits. **Test set: untouched.**

**Notebook 04 goals:** (1) visualize model performance, (2) map model results over Japan, (3) understand what the model fits (SHAP?).

**Notebook 04 started 2026-12-10: `notebooks/04_ANN_results.ipynb`.** Section 1 = v1 vs Masago & Lian Table 2 (full blossom) as a 3-panel dot plot (MAE, RMSE, R²). Two blanks left for me in 1.3 (z-units → days). Sections 2–4 are placeholders.
- Paper Table 2, full blossom, converted with target SD 10.97 days (ddof=0, all 4,814 rows): RF MAE 1.92 / RMSE 2.65 / R² 0.940; ANN 1.86 / 2.42 / 0.951; GBDT 1.73 / 2.26 / 0.955. (RMSE = √MSE × SD, not MSE × SD.)
- v1 (forecast, val): split 42 MAE 2.225 / RMSE 2.931 / R² 0.925; 5 re-splits 2.317 / 3.053 / 0.917.
- **Not like-for-like:** paper is retrospective (365 days); the paper never states which rows Table 2 scored (no train/test split described). Table 2 GBDT gives RMSE ≈ 2.26 days but their Table 3 says 1.48 → the two tables were likely computed on different rows (Table 3 probably includes training rows).
- **Retrospective twin of v1 (2026-12-14):** same model, cutoff 365 (Jun 1–May 31), temp, per_column_zscore, split rs=42, seeds 0–4, validation: **MAE 1.793 ± 0.070, RMSE 2.398 ± 0.106, R² 0.950 ± 0.005** (train MAE 1.332). File `ann_v1_retro_cutoff365_temp_seeds0-4_20261214.csv`. My prediction was ~2.1 (above the paper's ANN): wrong by 0.3 days, landed below it. Forecast → retrospective = 2.225 → 1.793, so most of the gap to the paper was the track. Seed SD is larger than at cutoff 273 (0.070 vs 0.025; seed 4 = 1.907). α30 was tuned for cutoff 273, not 365.
  - **Provenance:** the first file's rows say commit `5c9e5f6`, `working_tree_dirty=False`, but the filled-in cell was not in that commit (stale flag). **Resolved 2026-12-14:** section 1.7b re-ran it from clean commit `be84359` into `ann_v1_retro_cutoff365_temp_seeds0-4_clean_20261214.csv`; val MAE/RMSE/R², train MAE and iterations match exactly (max difference 0.00e+00). Cite the `_clean_` file. (Run by Claude from the notebook's committed cells via a script, so the cell outputs are not saved in the notebook.) Section 1.7b reads git state at run time, not from the setup cell.
  - Next: add the retrospective twin as a third blue row in the 1.5 plot.
- Masago's best ANN had **no middle layers** (n_layers=0, "initial layer" 90 units, relu): one hidden layer, same shape class as v1 (128,). The "middle layers = 60" setting is unused when n_layers=0.

**Decisions to make at the start of notebook 04 (before any code)**
- **Test set.** Goals 1–2 eventually need test-set predictions, which are evaluated exactly once. Decide first: train the final model on train only (2,888 rows) or train+val (3,851)? One seed, or the average of seeds 0-4? Until then, build every plot on **validation** predictions, then swap in test once.
- **Map caveat.** The split is random over station-years, so each station has only ~12 test rows (963 / 82). A per-station MAE from 12 rows has an SE of roughly 0.5 days: show n per station, and don't over-read single stations.
- **SHAP caveat.** 273 inputs are strongly correlated neighbouring days. Per-day SHAP values spread credit across neighbours and can be unstable; KernelSHAP on 273 features is also slow. Start with **permutation importance on grouped blocks** (e.g. weeks or months) on validation; SHAP on grouped features is a possible second step. Sanity-check against phenology (winter chilling, late-winter forcing).

## Goal
Predict Somei-Yoshino full-bloom day-of-year from daily temperatures (82 JMA stations, 1953-2020). Try to match literature values in document `1-s2.0-S1574954122002850-main.pdf`
Two tracks, reported separately: retrospective (all 365 days, June 1 – May 31) and forecast (`cutoff_doy=273`, June 1 – Feb 28). The old `cutoff_doy=60` (June 1 – July 30) is kept only as a label for past results.
All progress thusfar on ANN, but want to attempt gradient boosted decision trees (GBDT) and random forest (RF) models later 

## Data
- `target_df_20261021.csv`: contains, year, flower date 
- **Starting point for all new runs:** `merged_cleaned_coords_20261029.csv` (+ `.meta.json`), built in notebook 03 section 1. 4,814 rows; columns: `row_id` (index), station, year, lat, lon, 365 temps (`0.0`..`364.0`, day 0 = June 1 of previous year), `flower_date` (full-bloom DOY). Same rows and order as below, so the split is identical (verified).
- `merged_cleaned_df_20261021.csv`: 4,814 rows, columns: station, year, 365 temps (`0.0`..`364.0`, day 0 = June 1 of previous year), `flower_date`. Input to the file above.
- Split: train_test_split, random_state=42, 60/20/20 (2888/963/963). Test set is untouched.
- `station_coords.csv`: lat/lon per station, matched via NOAA ISD (USAF = "47" + obs_ID + "0"), all 82 matched
- Target: full bloom (confirmed, see top).
- lat/lon must NOT be passed to `run_ann_experiment` yet: it treats every column except station/year as a temperature.
- `x_cleaned_cherryblossoms.csv`: input derived from 'target_df_20261021.csv'
- `y_cleaned_cherryblossoms.csv`: target derived from 'merged_cleaned_df_20261021.csv'

## Results (validation MAE in days)
| Track | Model | Conditions | MAE |
|---|---|---|---|
| Full-year | ANN (64,64), alpha 100 | temp only, 5-seed mean | 1.886 |
| Full-year | same | temp+station, 5-seed mean | 1.605 |
| Full-year | same | temp+station+year, 5-seed mean | 1.597 |
| any | station-mean baseline | no weather | 3.817 |
| Cutoff 60 (Jun 1–Jul 30) | Linear | temp+station | 3.451 |
| Cutoff 60 (Jun 1–Jul 30) | ANN (64,64), alpha 100 | temp+station, seed 42 | 2.944 |
| Cutoff 60 (Jun 1–Jul 30) | ANN (64,64), alpha 10 | temp+station, seed 42 only | 2.485 (lucky seed: 5-seed mean is 2.631) |
| Cutoff 60 (Jun 1–Jul 30) | ANN (128,64), alpha 10 | temp+station, seeds 0-4 | 2.557 ± 0.029 (best 5-seed mean; `top_candidates_5seeds_20261024.csv`) |
| Cutoff 273 (Jun 1–Feb 28) | ANN, 4 tied: (64,64,64) α100, (128,64) α30, (128,) α30, (64,64) α100 | temp+station, seeds 0-4, best of 30-config grid | 1.927–1.957 (`ann_grid_cutoff273_temp+station_seeds0-4_20261030.csv`) |
| Cutoff 273 (Jun 1–Feb 28) | ANN, 4 tied: (128,) α30, (64,64,64) α100, (64,) α30, (64,64) α100 | temp, seeds 0-4, best of 30-config grid | 2.225–2.273 (`ann_grid_cutoff273_temp_seeds0-4_20261102.csv`) |
| Cutoff 273 (Jun 1–Feb 28) | same 4-config comparison as above | adding year to temp+station, paired over top 5 × seeds 0-4 | +0.009 ± 0.086: no effect (`ann_featuresets_gridtop5_cutoff273_seeds0-4_20261030.csv`) |

All results above use per_column_zscore, validation set, split random_state=42. "Full-year" rows have no CSV in `data/OUTPUTS/` (untraceable).

**Cutoff-273 results are now clean and reproducible (2026-11-15).** Notebook 03 section 14 re-ran all three cutoff-273 experiments (375 fits) from commit `540ebc9` with a clean working tree, into `*_clean_20261115.csv`. Every val MAE and iteration count matches the old `working_tree_dirty=True` CSVs exactly (max difference 0.00e+00 days). Cite the `_clean_20261115` files from now on; the old ones are kept for history.

## Decisions
- **2026-12-09: v1 final model uses `temp` only (no station).** Reasons: comparable with Masago & Lian (they use no station/coordinate features), simpler, less compute. Cost: about 0.30 days of val MAE (temp+station best 1.927 vs temp best 2.225, cutoff 273, seeds 0-4). The station results below stay as a documented finding.
- **2026-12-10: v1 final model = MLPRegressor (128,) α30, temp only, cutoff 273 (Jun 1–Feb 28), per_column_zscore.** Tied with (64,64,64) α100 on validation; chosen by the one-standard-error rule (simplest model within 1 SE of the best; Hastie, Tibshirani & Friedman, ESL §7.10). Test set still untouched.

- Station is one-hot encoded. It improves MAE by about 0.28 days. Year adds nothing detectable (0.008), so it is excluded.
- Alpha around 100 mattered far more than per-column vs global scaling.
- Cutoff 273, each feature set tuned on its own grid: station improves the best MAE by 0.30 days (2.225 → 1.927), about the same as full-year 0.28. Borrowed settings gave 0.36, inflated by (128,64), which needs α100 for temp but was tested at α30.
- The station effect depends on alpha: paired mean 0.57 days at α1, 0.09 days at α300. Quote it with its settings.
- Cutoff 273 preferred alpha: one-layer networks α30, (64,64) and (64,64,64) α100, for both feature sets. (128,64) is the exception (α30 with station, α100 without). A pattern from a coarse grid, cause not tested.

### Re-split robustness check (notebook 03 section 15, 2026-12-10)
MLPRegressor, temp, cutoff 273 (Jun 1–Feb 28), per_column_zscore, seeds 0-4, 5 new train/val splits (rs 0-4, 75/25 of the 3,851-row pool; test rows fixed and untouched) + split 42 as control. File: `ann_resplit_cutoff273_temp_2configs_seeds0-4_20261210.csv` (clean, commit 2d01aa3). Control: split 42 reproduces the clean grid exactly. The earlier `_20261209.csv` was run from uncommitted code (dirty); the clean run matches it exactly.

| | (128,) α30 | (64,64,64) α100 |
|---|---|---|
| Mean val MAE over 5 splits | 2.317 | 2.296 |
| Seed SD (mean within split) | 0.042 | 0.070 |
| Split SD (SD of 5 split means) | 0.073 | 0.054 |

- Paired difference (3-layer − 1-layer): mean −0.021, SD 0.087, SE 0.039 (95% interval about −0.13 to +0.09, t with 4 df), positive in 1 of 5 splits. **No detectable difference** (about 0.5 SE). Pre-registered rule (switch if 3-layer wins by > 0.05 with consistent sign): not met.
- Your prediction 1 (seeds vary more than splits): wrong for (128,), right for (64,64,64). Seeds give the 1-layer net similarly *performing* solutions (similar val MAE; not shown to be the same function), so the data split dominates; the 3-layer net's seed matters more. Split SD comes from only 5 split means: rough.
- Your prediction 2 (1-layer narrower seed spread in all 5 splits): held in 3 of 5. The 3-layer net is mostly as stable but occasionally gets a bad seed (split 2 seed 3: val 2.596, train 1.583 vs ~1.2–1.3 for its other seeds), i.e. a worse optimum, not overfitting. Not investigated further (would need many more seeds).
- **To read later:** ESL §7.10 (one-SE rule); Bouthillier et al. 2021, "Accounting for Variance in Machine Learning Benchmarks" (split vs init variance).

## Known problems / unverified
- Cutoff-60 seed confirmation is done (seeds 0-4, see table). The top 4 are within ~0.07 days of each other: no clear winner.
- Cutoff 273 top configurations are tied, and were selected on this validation set, so their means are slightly optimistic. (64,) α30 hit `max_iter` in 3 of 5 temp+station runs: not fully converged.
- RESOLVED 2026-11-15: dirty cutoff-273 CSVs (clean re-run reproduces them exactly, see above); Part 3 cell is in the notebook; `run_ann_experiment.py` docstring fixed (day 0 = June 1, cutoff 60 = Jun 1–Jul 30).
- Architecture: at each architecture's best alpha, all 5 tested architectures are tied (temp-only: 2.23–2.32). Deeper nets need larger alpha and have larger seed SD (64,64,64: 0.10 vs ~0.03). "Fewer layers is better" is NOT supported; preferring one layer is a parsimony choice.
- All selection so far is on ONE validation split (rs=42). Seeds measure init noise only, not which rows landed in validation.
- Tail errors only measured on the full-year model.
- The paper's MAE is in z-units. Converted by multiplying by the target SD (11.0 days), about 1.7-1.9 days.

## Do not trust
- Old 60-run grid and its top-10 table (the function had no alpha argument then)
- Linear Regression 2.775 (old 4,921-row split)

## Next steps
**Decision 2026-11-15: freeze the ANN and ship a v1.** Further architecture/alpha/seed tuning works below the 0.05-day noise floor. Plan:
1. ~~Clean-up for reproducibility~~ (done 2026-11-15)
2. ~~Robustness: train/val re-splits~~ (done 2026-12-10, see "Re-split robustness check" above)
3. ~~Choose the final model~~ → **(128,) α30, temp only.** Next: evaluate the test set once (your call).
4. Per-station test errors (feeds the map).
5. Summary notebook. 6. Website with a map of Japan. GBDT/RF = v2.
Before going public: check JMA data redistribution terms; don't commit the NetCDF.

Older ideas, now parked:
1. Add a `temp+latlon` feature label to `run_ann_experiment` and compare it with temp+station at cutoff 273, on its own grid (can 2 numbers replace 82 one-hots?). Finish section 12 of notebook 03 and commit it first. (An earlier feature run with settings borrowed from cutoff 60 is in `ann_featuresets_top5_cutoff273_seeds0-4_20261030.csv`; made from uncommitted notebook code.)
2. Tail analysis on the winner
3. Optuna on the cutoff-273 track
4. GBDT
5. RF