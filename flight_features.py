"""Schedule-only features shared by BTS model training and prediction."""
from datetime import datetime
from math import asin, cos, radians, sin, sqrt

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from airports import AIRPORT_COORDINATES, normalize_airport_code


CATEGORICAL_FEATURES = [
    "Airline",
    "Origin_Airport",
    "Destination_Airport",
]
NUMERIC_FEATURES = [
    "Scheduled_Departure_Hour",
    "Scheduled_Departure_Minute",
    "Day_of_Week",
    "Month",
    "Distance_Miles",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EARTH_RADIUS_MILES = 3958.7613


def airport_distance_miles(origin, destination):
    """Return the great-circle distance between two OurAirports coordinates."""
    origin = normalize_airport_code(origin)
    destination = normalize_airport_code(destination)
    if origin not in AIRPORT_COORDINATES:
        raise ValueError(f"No OurAirports coordinates found for {origin!r}.")
    if destination not in AIRPORT_COORDINATES:
        raise ValueError(f"No OurAirports coordinates found for {destination!r}.")

    origin_lat, origin_lon = AIRPORT_COORDINATES[origin]
    destination_lat, destination_lon = AIRPORT_COORDINATES[destination]
    lat1, lon1, lat2, lon2 = map(
        radians, (origin_lat, origin_lon, destination_lat, destination_lon)
    )
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        sin(delta_lat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MILES * asin(sqrt(min(1.0, haversine)))


def transform_dataset_rows(raw):
    """Convert normalized BTS records to the eight schedule-only model fields."""
    required = {
        "carrier_code",
        "origin_airport",
        "destination_airport",
        "scheduled_departure_dt",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError("Missing required BTS dataset columns: " + ", ".join(missing))

    scheduled = pd.to_datetime(raw["scheduled_departure_dt"], errors="coerce")
    if scheduled.isna().any():
        raise ValueError("Scheduled departure must contain valid date/time values.")

    airlines = raw["carrier_code"].astype("string").str.strip().str.upper()
    origins = raw["origin_airport"].astype("string").map(normalize_airport_code)
    destinations = raw["destination_airport"].astype("string").map(normalize_airport_code)
    if airlines.isna().any() or airlines.eq("").any():
        raise ValueError("Every flight must have an airline code.")
    if origins.isna().any() or origins.eq("").any():
        raise ValueError("Every flight must have an origin airport code.")
    if destinations.isna().any() or destinations.eq("").any():
        raise ValueError("Every flight must have a destination airport code.")

    latitude = {code: coordinates[0] for code, coordinates in AIRPORT_COORDINATES.items()}
    longitude = {code: coordinates[1] for code, coordinates in AIRPORT_COORDINATES.items()}
    origin_lat = origins.map(latitude)
    origin_lon = origins.map(longitude)
    destination_lat = destinations.map(latitude)
    destination_lon = destinations.map(longitude)
    missing_coordinates = sorted(
        set(origins[origin_lat.isna()].astype(str))
        | set(destinations[destination_lat.isna()].astype(str))
    )
    if missing_coordinates:
        raise ValueError(
            "No OurAirports coordinates found for: " + ", ".join(missing_coordinates)
        )

    lat1 = np.radians(origin_lat.to_numpy(dtype=float))
    lon1 = np.radians(origin_lon.to_numpy(dtype=float))
    lat2 = np.radians(destination_lat.to_numpy(dtype=float))
    lon2 = np.radians(destination_lon.to_numpy(dtype=float))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    distance = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))

    scheduled = scheduled.reset_index(drop=True)
    return pd.DataFrame({
        "Airline": airlines.reset_index(drop=True),
        "Origin_Airport": origins.reset_index(drop=True),
        "Destination_Airport": destinations.reset_index(drop=True),
        "Scheduled_Departure_Hour": scheduled.dt.hour,
        "Scheduled_Departure_Minute": scheduled.dt.minute,
        "Day_of_Week": scheduled.dt.day_of_week,
        "Month": scheduled.dt.month,
        "Distance_Miles": distance,
    }, columns=FEATURES)


def build_prediction_row(flight):
    """Build model inputs from a validated scheduled flight."""
    scheduled = datetime.strptime(
        f"{flight['date']} {flight['time']}", "%Y-%m-%d %H:%M"
    )
    origin = normalize_airport_code(flight["origin"])
    destination = normalize_airport_code(flight["destination"])
    return {
        "Airline": flight["airline"].strip().upper(),
        "Origin_Airport": origin,
        "Destination_Airport": destination,
        "Scheduled_Departure_Hour": scheduled.hour,
        "Scheduled_Departure_Minute": scheduled.minute,
        "Day_of_Week": scheduled.weekday(),
        "Month": scheduled.month,
        "Distance_Miles": airport_distance_miles(origin, destination),
    }


class GradientBoostingFeatureEncoder(BaseEstimator, TransformerMixin):
    """Encode categoricals within HistGradientBoosting's 255-bin limit."""

    def __init__(self, max_categories=255):
        self.max_categories = max_categories

    def fit(self, X, y=None):
        self.category_codes_ = {}
        self.other_codes_ = {}
        for feature in CATEGORICAL_FEATURES:
            counts = X[feature].astype("string").value_counts(dropna=False)
            values = counts.index.astype(str).tolist()
            if len(values) > self.max_categories:
                kept = values[:self.max_categories - 1]
                self.category_codes_[feature] = {
                    value: index for index, value in enumerate(kept)
                }
                self.other_codes_[feature] = len(kept)
            else:
                self.category_codes_[feature] = {
                    value: index for index, value in enumerate(values)
                }
                self.other_codes_[feature] = (
                    0 if values else 0
                )
        return self

    def transform(self, X):
        encoded = np.empty((len(X), len(FEATURES)), dtype=np.float32)
        for index, feature in enumerate(CATEGORICAL_FEATURES):
            codes = self.category_codes_[feature]
            values = X[feature].astype("string").astype(str)
            unknown = self.other_codes_[feature]
            encoded[:, index] = values.map(codes).fillna(unknown).to_numpy(dtype=np.float32)
        for index, feature in enumerate(NUMERIC_FEATURES, start=len(CATEGORICAL_FEATURES)):
            encoded[:, index] = pd.to_numeric(X[feature], errors="raise").to_numpy(
                dtype=np.float32
            )
        return encoded

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES, dtype=object)
