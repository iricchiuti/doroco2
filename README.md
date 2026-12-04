# CO₂ forecast, 30 minutes ahead

`predict.py` predicts the indoor CO₂ concentration (ppm) **30 minutes after the last reading** in a CSV of raw sensor data. The model is a scikit-learn pipeline (StandardScaler + Lasso) saved in `model.joblib`.

## Install

Python 3.11 or newer is needed (pandas 3 requires it).

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The scikit-learn version is pinned because `model.joblib` was saved with 1.9.0.

## Run

Keep `predict.py`, `model.joblib` and your CSV together, then run:

```
python predict.py --input new_data.csv
```

Example output:

```
Last reading: 2026-10-28 13:20:10.185230+00:00
Predicted CO2 in 30 minutes: 672 ppm (672.04 ppm)
```

## Input CSV

One row per sensor reading, about every 15 seconds, with a header row. The script needs at least **481 rows (about 2 hours)**, because it builds lag features up to 120 minutes back. More rows are fine, and only the latest reading is predicted.

Required columns (others, such as `pm10`, `sound` and `pressure`, are ignored):

| column | meaning |
|---|---|
| time | ISO timestamp, e.g. `2026-10-28T13:20:10+00:00` |
| co2 | CO₂ in ppm |
| temperature | °C |
| humidity | % relative humidity |
| tvoc | TVOC |
| pm25 | PM2.5 |

`new_data.csv` is a ready example: the last 500 readings (about 2 hours) of the project data, 2026-10-28 11:15 to 13:20 UTC.

## Edge cases tried

- **Too little data** (100 rows): stops with a clear message that at least 481 rows are needed.
- **Missing column** (`tvoc` removed): stops and lists the missing column.
- **Missing CO₂ value in the newest row**: still predicts (672.00 vs 672.04 ppm). The model uses CO₂ from 60 and 120 minutes ago and a 30-minute average, so one missing recent value barely matters.
- **Missing CO₂ value inside the history window** (an earlier row): still predicts (672.04 ppm), because the 30-minute average skips it. If the value lands exactly on a lag position (60 or 120 minutes before the latest reading), the script stops with a "missing/invalid values" message. Missing `tvoc`, `pm25`, `temperature` or `humidity` in the newest row also stops the run.

## Speed

The median time for one prediction is **0.64 ms** (model only, 1,000 runs, one row). Loading the CSV, building features and predicting takes about **4.6 ms** (median of 50 runs), not counting Python and model start-up. Timings come from the machine used here and will differ on yours.

## Limitations

- Trained on about 7 days of data from one sensor and room (21–28 Oct 2026). It may not transfer to other rooms or seasons.
- On the held-out last 20% of the data the model explains only about half of the variance (R² ≈ 0.50, MAE ≈ 25 ppm). Its accuracy is moderate and it should not drive automatic decisions.
- Needs 2 hours of continuous, evenly spaced (about 15 s) data. Lags are counted in rows, not minutes, so gaps or a different sampling rate give wrong features without any warning.
- No handling of sensor drift, recalibration or changes in room use, and no live data feed. It works on CSV files only.
