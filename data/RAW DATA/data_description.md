# Data description: Somei-Yoshino phenology and daily mean temperature

This dataset contains station-level phenological observations of Somei-Yoshino cherry blossoms and corresponding daily mean temperature observations.

## Files

### `somei_open_2020_en_station_names.csv`

Response variable: flowering dates of Somei-Yoshino cherry trees.

- Format: CSV
- Rows: 82 observation stations
- Columns: 70
- Column structure:
  - `obs_ID`: observation station ID
  - `obs_name`: observation station name in English
  - `1953`–`2020`: annual flowering dates in day-of-year (DOY) format
- Missing values are represented as blank/NaN values.
- Confirmed missing values: 624 out of 5,576 annual station-year records.
- Confirmed observed value range: DOY 70–146.

### `somei_full_2020_en_station_names.csv`

Response variable: full-bloom dates of Somei-Yoshino cherry trees.

- Format: CSV
- Rows: 82 observation stations
- Columns: 70
- Column structure:
  - `obs_ID`: observation station ID
  - `obs_name`: observation station name in English
  - `1953`–`2020`: annual full-bloom dates in day-of-year (DOY) format
- Missing values are represented as blank/NaN values.
- Confirmed missing values: 655 out of 5,576 annual station-year records.
- Confirmed observed value range: DOY 79–151.

### `tas_0601_somei_rev.nc`

Explanatory variable: daily mean air temperature observations.

- Format: NetCDF4/HDF5
- Main variable: `tas`
- Variable long name: daily average temperature
- Units: degrees celsius
- Data type: float64
- Missing value: NaN
- Dimensions:
  - `station = 82`
  - `year = 68`
  - `day = 365`
- Shape of `tas`: `(station, year, day) = (82, 68, 365)`
- `station`: 3-digit observation station IDs
- `year`: 1953–2020
- `day`: 0–364

For each target year, the daily temperature sequence covers the period from June 1 of the previous year to May 31 of the target year. Leap days are removed, so each annual sequence contains exactly 365 days.

For example, for `year = 1953`, the `day` dimension corresponds to June 1, 1952 through May 31, 1953, excluding February 29 if applicable.

Confirmed temperature range, excluding missing values:

- Minimum: -20.6 °C
- Maximum: 34.0 °C
- Missing values: 17,025 out of 2,035,240 records

