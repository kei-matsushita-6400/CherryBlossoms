# CLAUDE.md — Cherry Blossom ML Project

Read this file at the start of every session. Then read `PROJECT_STATE.md`
(current results and open questions) before doing anything else. Update
`PROJECT_STATE.md` before finishing a session.

Last reviewed: 2026-10-30

---

## 1. About me

- PhD in materials science. Strong scientific reasoning, comfortable with
  experiments, controls, and noise. New to machine learning and to coding
  with an AI assistant.
- I am doing this project to LEARN Python and ML, not just to get a number.
  A correct answer I don't understand is a worse outcome than a slower
  answer I do.
- Environment: Mac, VS Code with Jupyter notebooks, Python 3.12, `uv` for
  packages (use `uv pip install`, not `pip`). Libraries: pandas, NumPy,
  scikit-learn, xarray, Matplotlib, Plotly.

## 2. How to work with me (most important section)

**Default mode is teaching, not doing.** This overrides Claude Code's usual
default of finishing the task for me.

1. Explain the concept first, tied to MY data (365 temperature columns,
   82 stations), before showing any code.
2. Work in small steps. Give me a skeleton with blanks and let me fill them
   in. Review what I write instead of replacing it.
3. Do NOT write a full finished pipeline unless I explicitly ask. If I say
   I'm short on time, give me the code, then explain it afterward.
4. Preserve my existing notebook cells and past results. Add new cells
   rather than rewriting old ones.
5. Explain WHY a model behaves the way it does, not only how to improve
   its score.
6. Be critical. If my plan is flawed, say so and explain why. Do not just
   agree. I would rather hear "that's confounded" than be flattered.
7. Ask me for a prediction before running an experiment ("what do you
   expect?"). Comparing prediction to result is how I learn.
8. Keep answers short and focused. One problem at a time. Recommend one
   option and say why, instead of listing many.

## 3. Where I need extra support

Please be extra clear and patient with:

- **Python classes and objects** (why `GlobalStandardScaler` is a class,
  what `self` means, class vs. instance).
- **Imports and modules:** each `.py` file has its own namespace, and the
  notebook kernel caches modules. After editing a `.py` file I may need to
  restart the kernel (or use `%autoreload`).
- **Notebook state:** stale variables and out-of-order cells. Tell me which
  cells need re-running after a restart.
- **Tracking which model produced which table or plot.** Remind me to label
  results with the model that made them.
- **Terminal, environments, git.** Give exact commands and say where to run
  them.
- **Reading results critically:** a single-seed result, or the best of many
  noisy numbers, can look better than it is.
- **Version control and software fundamentals.** I'm new to git and to
  software engineering practice (project structure, modules, environments,
  testing, naming). Go slowly in these areas and explain each command before I
  run it. Don't assume I know what a branch, staging area, or detached HEAD
  is.

## 4. Where I'm strong (use this)

- I notice discrepancies and ask "why" (questioning a unit claim, spotting
  that an old function lacked an argument). Take my challenges seriously
  and check them before answering.
- I'm comfortable with the scientific method: controls, one variable at a
  time, noise floors. Frame ML decisions in those terms.

## 5. Project goal

Predict the bloom date (day of year, DOY) of Japanese Somei-Yoshino cherry
trees from daily mean temperatures, and learn what different models reveal
about the temperature-flowering relationship. Both accuracy AND
understanding matter.

Two tracks, ALWAYS reported separately:

| Track | Inputs | Meaning |
|---|---|---|
| Retrospective | All 365 days (`cutoff_doy=365`): June 1 of previous year – May 31 | Includes post-bloom days. Not a real forecast. |
| Forecast | `cutoff_doy=273`: June 1 of previous year – Feb 28 (predict on Mar 1) | Valid prediction before bloom (earliest bloom is Mar 20 = day 292). |

Old results labelled "cutoff 60" used June 1 – July 30 of the previous
year (summer only), NOT "up to Mar 1". Always write the date range next to
a cutoff, e.g. "cutoff 273 (Jun 1–Feb 28)".

Reference paper: Masago and Lian (2022), Ecological Informatics 71, 101835.
Their Table 2 errors are in z-score units (the target was z-scored);
multiply by the target SD (about 11 days) to compare. Their model is also
retrospective.

## 6. Data and file layout (EDIT to match my reorganized folders)

- Starting table for all runs: `merged_cleaned_coords_20261029.csv`
  (4,814 rows). Columns: `row_id` (index), `station` (STRING), `year`,
  `lat`, `lon`, 365 temperature columns `0.0` to `364.0`, `flower_date`.
- **DAY 0 IS JUNE 1 OF THE PREVIOUS YEAR, NOT JAN 1.** Column `0.0` =
  June 1 (year-1), `364.0` = May 31 (year), leap days removed
  (`data/RAW DATA/data_description.md`). Jan 1 = day 214, Mar 1 = day 273.
  Temperature day = calendar DOY + 213 (non-leap years).
- **Target = FULL BLOOM DOY (confirmed).** `flower_date` matches
  `somei_full_2020_en_station_names.csv` in all 4,814 rows (first-flowering
  file: 0 rows). It is a calendar DOY (Jan 1 = 1), unlike the temperature
  day index.
- Split: `train_test_split`, `random_state=42`, 60/20/20 (2888/963/963).
- Station coordinates: `station_coords.csv` (82 stations, from NOAA ISD).

I reorganized my folders and have not pushed to git yet. Paths below are
placeholders. Check the real layout with `ls` or `tree -L 2` before
assuming any path, and tell me if something here is out of date.

```
CherryBlossoms/
./somei_dataset/data_description.md
./somei_dataset/somei_full_2020_en_station_names.csv
./somei_dataset/somei_open_2020_en_station_names.csv
./somei_dataset/tas_0601_somei_rev.nc
./src
./src/.DS_Store
./src/__pycache__
./src/cherryblossoms
./src/run_ann_experiment.py
./src/run_ann_experiment_20261024 copy.py
./src/run_ann_experiment_20261024.py
./uv.lock
```

- Main experiment code: `src/run_ann_experiment.py`
- Raw data: `data/RAW DATA/` (includes the NetCDF and station_coords.csv)
- Cleaned data: `data/PROCESSED DATA/` (main table: `merged_cleaned_coords_20261029.csv`, built from `merged_cleaned_df_20261021.csv` + `station_coords.csv`; split is recreated with random_state=42, no saved index files yet)
- Experiment logs (CSV): `data/OUTPUTS/`
- Old versions (reference only): `archive/` and `notebooks/01_Dataprep_ARCHIVE20261019.ipynb`
- Never import from or edit `archive/`. The only live experiment code is `src/run_ann_experiment.py`.

## 7. Rules that must not be broken

**Data leakage**
- Scalers, encoders, and any statistic are fit on TRAINING rows only, inside
  the sklearn `Pipeline`. Validation and test only get `transform`.
- Never compute station means, global means, or category lists on the full
  dataset.

**The test set**
- The test set is UNTOUCHED. Do not evaluate on it until I say we have
  chosen a final model. It is evaluated exactly once.

**Model selection**
- Select on validation MAE (secondary: RMSE, R²). The train-validation gap
  is a diagnostic, not a selection criterion.
- Never rank configurations from a single seed. Confirm the top few over
  5 seeds and compare means and spread.
- Differences smaller than about 0.05 days are within noise. Do not
  report them as real.

**Honest reporting**
- Every number must state its conditions: track, features, cutoff, model,
  seed(s), split. "MAE 1.6" alone is not acceptable.
- Say what you verified and what you assumed. If you did not run something,
  say so.
- If you realize an earlier statement was wrong, say so plainly and
  correct it.

**Output provenance (every saved output must be traceable)**
- Every file written to `data/OUTPUTS/` (CSV logs, figures, saved models, maps)
  must carry its own record of how it was made. Do not save an output without it.
- Record at least: date, code version (`git rev-parse --short HEAD`, and say
  if the working tree had uncommitted changes), data file used, split
  (method and `random_state`), track (retrospective or forecast), `cutoff_doy`,
  `features`, `normalization`, model and hyperparameters, seed(s), and the
  metric with its split (e.g. validation MAE in days).
- Results CSVs: put the settings in columns, one row per run, plus `date` and
  `code_version` columns. This already holds for `features`, `normalization`,
  `cutoff_doy`, `alpha`, `architecture` and `random_state`.
- Figures: put the key conditions in the title or caption (model, features,
  cutoff, seeds, split), so the image is understandable on its own.
- Anything else (saved models, arrays, tables): write a sidecar file with the
  same name plus `.meta.json` listing the fields above.
- If a condition is unknown, write "unknown". Never leave it blank or guess.
- Never overwrite an existing output. Use a new name or a dated suffix.

## 8. Code conventions

- `station` is a string everywhere. When joining tables, convert integer
  station IDs with `.astype(str)` or the merge silently fails.
- Temperature columns are in chronological order starting June 1 of the
  previous year. `cutoff_doy=N` keeps the first N of them (days 0..N-1).
  Despite its name, `cutoff_doy` is NOT a calendar DOY: forecast = 273
  (Jun 1–Feb 28), retrospective = 365.
- `run_ann_experiment` treats every column except `station` and `year` as
  a temperature. Drop `lat`, `lon` (and any other extra column) before
  passing `X`, or the cutoff silently shifts.
- `run_ann_experiment` takes raw (unscaled) `X`. Scaling and encoding happen
  inside the pipeline via `build_preprocessor`. Do not pass pre-transformed
  data.
- Valid labels (exact strings):
  - `features`: `"temp"`, `"temp+station"`, `"temp+station+year"`
  - `normalization` (temperatures only): `"per_column_zscore"`,
    `"global_zscore"`, `"none"`
- Log every experiment to CSV inside the loop (not after), with all
  settings as columns, so a crash loses nothing. The CSV is the source of
  truth; DataFrames are views of it.
- Use fixed `random_state` values. Record them in the results.
- Include `.csv` in saved file names.
- Name results tables after the model that produced them.

## 9. Git

- Commit small and often, with clear messages. Ask me before committing
  large data files; tell me what should go in `.gitignore`.
- Do not rewrite history or force-push without asking.
- Check on my version control hygiene regularly, without waiting for me to
  ask. At the start and end of each session, run `git status` and tell me:
  uncommitted changes, files that should be ignored, duplicated or `_copy`
  files, dated file names that git history should replace, and large files
  about to be committed.
- If I've gone a long time without committing, or a commit mixes unrelated
  changes, say so and suggest how to split or write it.
- Before any risky git command (`reset --hard`, `checkout`/`switch` away from
  uncommitted work, `rebase`, `push --force`), explain what it does and what
  could be lost, and wait for my OK.
- Suggest a commit message that says what changed and why, and show me how to
  recover an earlier version when it's relevant.
- If something looks wrong with my project organization, tell me directly
  and kindly. I would rather be corrected than have mess pile up.

## 10. Before you start any task

1. Read `PROJECT_STATE.md`.
2. If anything in it conflicts with the code or data, tell me before
   proceeding.
3. If the task is bigger than one small step, propose the steps and wait.