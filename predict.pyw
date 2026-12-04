
import argparse
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# Locked feature schema required by the production pipeline (15s sampling: 30m=120, 60m=240, 120m=480 rows)
FEATURE_COLUMNS = [
    "lag_60min",
    "lag_120min",
    "rolling_mean_30min",
    "temp_humidity_interaction",
    "tvoc",
    "pm25",
]

RAW_REQUIRED_COLUMNS = ["time", "co2", "temperature", "humidity", "tvoc", "pm25"]
MIN_ROWS_FOR_2H_LAG = 481  # 480 rows for lag_120min + at least 1 current row

# Default path anchored next to predict.py (with fallback for notebook/interactive execution)
try:
    DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
except NameError:
    DEFAULT_MODEL_PATH = Path.cwd() / "model.joblib"


def load_production_model(model_path=DEFAULT_MODEL_PATH):
    """Loads the serialized Scikit-Learn 30-minute-ahead CO2 pipeline from disk."""
    resolved_path = Path(model_path)
    try:
        return joblib.load(resolved_path)
    except FileNotFoundError:
        print(f"Error: Model artifact '{resolved_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)


def build_features_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Replicates the exact feature engineering from training on raw 15-second sensor data:
    - 1 min = 4 rows
    - rolling_mean_30min: 120 rows
    - lag_60min: 240 rows
    - lag_120min: 480 rows
    - temp_humidity_interaction: temperature * humidity
    """
    missing_raw = [col for col in RAW_REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_raw:
        raise ValueError(
            f"Missing required raw sensor columns: {missing_raw}\n"
            f"Expected raw columns: {RAW_REQUIRED_COLUMNS}"
        )

    df = raw_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    df["rolling_mean_30min"] = df["co2"].rolling(window=120, min_periods=1).mean()
    df["lag_60min"] = df["co2"].shift(240)
    df["lag_120min"] = df["co2"].shift(480)
    df["temp_humidity_interaction"] = df["temperature"] * df["humidity"]

    return df


def validate_and_align_schema(input_data: pd.DataFrame) -> pd.DataFrame:
    """
    Validates that all required feature columns are present and ordered identically
    to the training schema.
    """
    missing_cols = [col for col in FEATURE_COLUMNS if col not in input_data.columns]
    if missing_cols:
        raise ValueError(
            f"Schema Validation Failed! Missing required feature columns: {missing_cols}\n"
            f"Expected schema: {FEATURE_COLUMNS}"
        )
    return input_data[FEATURE_COLUMNS]


def predict_from_csv(input_csv_path: str, model_path=DEFAULT_MODEL_PATH):
    """Loads raw CSV, computes features, validates 2-hour history, and predicts on the latest row."""
    csv_path = Path(input_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV file not found: '{csv_path}'")

    raw_df = pd.read_csv(csv_path)
    if len(raw_df) < MIN_ROWS_FOR_2H_LAG:
        raise ValueError(
            f"Not enough rows in '{csv_path}' ({len(raw_df)} rows). "
            f"At least {MIN_ROWS_FOR_2H_LAG} rows (~2 hours at 15s sampling) are required for lag_120min."
        )

    featured_df = build_features_from_raw(raw_df)
    latest_row = validate_and_align_schema(featured_df.iloc[[-1]]).replace([np.inf, -np.inf], np.nan)

    if latest_row.isna().any().any():
        missing_vals = latest_row.columns[latest_row.isna().iloc[0]].tolist()
        raise ValueError(
            f"Latest row has missing/invalid values in columns: {missing_vals}. "
            "Check that your CSV has at least 2 hours of valid readings and no NaNs in the latest window."
        )

    model = load_production_model(model_path)
    prediction = float(model.predict(latest_row)[0])
    last_timestamp = featured_df["time"].iloc[-1]
    return last_timestamp, prediction


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict CO2 (ppm) 30 minutes ahead from raw 15-second sensor CSV data."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw sensor CSV file (e.g., new_data.csv)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        last_time, pred_ppm = predict_from_csv(args.input)
        print(f"Last reading: {last_time}")
        print(f"Predicted CO2 in 30 minutes: {pred_ppm:.0f} ppm ({pred_ppm:.2f} ppm)")
    except Exception as err:
        print(f"Prediction failed: {err}", file=sys.stderr)
        sys.exit(1)
