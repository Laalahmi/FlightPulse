
from pathlib import Path
from datetime import date, time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

# ============================================================
# 1. Model loading
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "final_model"
    / "flightpulse_final_model.joblib"
)

@lru_cache(maxsize=1)
def load_model():
    """Load the frozen FlightPulse model artifact."""
    return joblib.load(MODEL_PATH)

# ============================================================
# 2. Deterministic feature engineering
# ============================================================

def get_season(month):
    """Return the meteorological season."""

    if month in (12, 1, 2):
        return "winter"

    if month in (3, 4, 5):
        return "spring"

    if month in (6, 7, 8):
        return "summer"

    return "fall"

def encode_time(scheduled_time):
    """Generate hour and cyclical time features."""

    fractional_hour = (
        scheduled_time.hour
        + scheduled_time.minute / 60
    )

    angle = 2 * np.pi * fractional_hour / 24

    return {
        "hour": scheduled_time.hour,
        "sin": np.sin(angle),
        "cos": np.cos(angle)
    }

def build_features(
    flight_date,
    carrier,
    origin,
    destination,
    departure_time,
    arrival_time,
    distance,
    scheduled_duration
):
    """Construct the deterministic FlightPulse features."""

    departure = encode_time(departure_time)
    arrival = encode_time(arrival_time)

    carrier = carrier.strip().upper()
    origin = origin.strip().upper()
    destination = destination.strip().upper()

    features = {
        "DISTANCE": distance,
        "CRS_ELAPSED_TIME": scheduled_duration,

        "departure_hour": departure["hour"],
        "arrival_hour": arrival["hour"],

        "day_of_week": flight_date.weekday(),
        "month_of_year": flight_date.month,

        "is_weekend": int(
            flight_date.weekday() >= 5
        ),

        "departure_time_sin": departure["sin"],
        "departure_time_cos": departure["cos"],

        "arrival_time_sin": arrival["sin"],
        "arrival_time_cos": arrival["cos"],

        "OP_UNIQUE_CARRIER": carrier,
        "ORIGIN": origin,
        "DEST": destination,

        "route": f"{origin}_{destination}",

        "season": get_season(flight_date.month)
    }

    return pd.DataFrame([features])

# ============================================================
# 3. Frozen historical encoding
# ============================================================

def apply_historical_encoding(data, artifact):
    """Apply the saved historical disruption-rate mappings."""

    data = data.copy()

    historical_mapping = artifact["historical_mapping"]

    global_rate = historical_mapping["global_rate"]

    rate_features = artifact[
        "transformation_config"
    ]["historical_rate_features"]

    for feature, encoded_feature in rate_features.items():

        mapping = historical_mapping["mappings"][feature]

        data[encoded_feature] = (
            data[feature]
            .map(mapping)
            .fillna(global_rate)
            .astype("float32")
        )

    return data

# ============================================================
# 4. Frozen model preprocessing
# ============================================================

def preprocess_features(data, artifact):
    """Prepare the final 19 numerical model predictors."""

    data = apply_historical_encoding(data, artifact)

    config = artifact["transformation_config"]

    preprocessor = artifact["common_preprocessor"]

    duration_config = config["duration_imputation"]

    # Scheduled duration cleaning and imputation

    duration = pd.to_numeric(
        data["CRS_ELAPSED_TIME"],
        errors="coerce"
    )

    duration = duration.where(
        np.isfinite(duration)
        & duration.between(
            duration_config["minimum_valid_duration"],
            duration_config["maximum_valid_duration"]
        ),
        np.nan
    )

    data["CRS_ELAPSED_TIME"] = duration.fillna(
        preprocessor["duration_median"]
    )

    # One-hot season encoding

    for season in config["one_hot_features"]["season"]:

        data[f"season_{season}"] = (
            data["season"] == season
        ).astype("float32")

    # Preserve the exact feature order used during training

    X = data[
        artifact["feature_names"]
    ].astype("float32")

    return X

# ============================================================
# 5. Flight disruption prediction
# ============================================================

def predict_disruption(
    flight_date,
    carrier,
    origin,
    destination,
    departure_time,
    arrival_time,
    distance,
    scheduled_duration
):
    """Predict disruption probability for a scheduled flight."""

    artifact = load_model()

    model = artifact["model"]

    threshold = artifact["classification_threshold"]

    raw_features = build_features(
        flight_date=flight_date,
        carrier=carrier,
        origin=origin,
        destination=destination,
        departure_time=departure_time,
        arrival_time=arrival_time,
        distance=distance,
        scheduled_duration=scheduled_duration
    )

    X = preprocess_features(raw_features, artifact)

    positive_class_index = list(model.classes_).index(1)

    probability = float(
        model.predict_proba(X)[0, positive_class_index]
    )

    prediction = int(probability >= threshold)

    return {
        "probability": probability,
        "threshold": float(threshold),
        "prediction": prediction,

        "warning": bool(prediction),

        "status": (
            "Disruption warning"
            if prediction == 1
            else "No disruption warning"
        ),

        "historical_rates": {
            "carrier": float(
                X["carrier_disruption_rate"].iloc[0]
            ),
            "origin": float(
                X["origin_disruption_rate"].iloc[0]
            ),
            "destination": float(
                X["destination_disruption_rate"].iloc[0]
            ),
            "route": float(
                X["route_disruption_rate"].iloc[0]
            )
        },

        "features": X
    }

# ============================================================
# 6. Available airline and airport categories
# ============================================================

def get_available_categories():
    """Retrieve categories from the frozen historical mappings."""

    artifact = load_model()

    mappings = artifact["historical_mapping"]["mappings"]

    return {
        "carriers": sorted(
            mappings["OP_UNIQUE_CARRIER"].keys()
        ),
        "origins": sorted(
            mappings["ORIGIN"].keys()
        ),
        "destinations": sorted(
            mappings["DEST"].keys()
        ),
        "routes": sorted(
            mappings["route"].keys()
        )
    }

# ============================================================
# 7. Quick local test
# ============================================================

if __name__ == "__main__":

    result = predict_disruption(
        flight_date=date(2026, 12, 1),
        carrier="AA",
        origin="JFK",
        destination="LAX",
        departure_time=time(14, 30),
        arrival_time=time(17, 45),
        distance=2475,
        scheduled_duration=375
    )

    print("\nFlightPulse prediction")
    print("-" * 40)

    print(
        f"Disruption probability: "
        f"{result['probability']:.2%}"
    )

    print(
        f"Decision threshold: "
        f"{result['threshold']:.2%}"
    )

    print(f"Status: {result['status']}")

    print("\nHistorical disruption rates:")

    for name, rate in result["historical_rates"].items():
        print(f"{name.capitalize()}: {rate:.2%}")

    print("\nModel input shape:", result["features"].shape)