"""Train and evaluate SkyCast's schedule-only model on recent BTS records."""
import argparse
import glob
import json
import os
import tempfile
import warnings
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from airports import AIRPORTS
from flight_features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    GradientBoostingFeatureEncoder,
    NUMERIC_FEATURES,
    transform_dataset_rows,
)


TRAIN_MONTHS = [
    "2025-11", "2025-12", "2026-01", "2026-02",
    "2026-03", "2026-04", "2026-05", "2026-06",
]
VALIDATION_MONTHS = ["2026-07", "2026-08"]
TEST_MONTHS = ["2026-09", "2026-10"]
ALL_MONTHS = TRAIN_MONTHS + VALIDATION_MONTHS + TEST_MONTHS
RAW_COLUMNS = [
    "carrier_code",
    "origin_airport",
    "destination_airport",
    "departure_delay",
    "cancelled_code",
    "scheduled_departure_dt",
]
RANDOM_SEED = 42
CHUNK_SIZE = 100_000
BASELINE_SMOOTHING = 50.0
TARGET = "departure_delay >= 15 minutes"


def prepare_chunk(raw):
    delay = pd.to_numeric(raw["departure_delay"], errors="coerce")
    cancelled = raw["cancelled_code"].astype("string").str.strip().str.upper()
    scheduled = pd.to_datetime(raw["scheduled_departure_dt"], errors="coerce")
    carrier = raw["carrier_code"].astype("string").str.strip()
    origin = raw["origin_airport"].astype("string").str.strip()
    destination = raw["destination_airport"].astype("string").str.strip()
    valid = (
        cancelled.eq("N")
        & delay.notna()
        & scheduled.notna()
        & carrier.notna()
        & carrier.ne("")
        & origin.notna()
        & origin.ne("")
        & destination.notna()
        & destination.ne("")
    ).fillna(False)
    if not valid.any():
        return pd.DataFrame(columns=FEATURES), np.array([], dtype=np.int8)

    eligible = raw.loc[valid].reset_index(drop=True)
    X = transform_dataset_rows(eligible)
    y = (delay.loc[valid].to_numpy(dtype=float) >= 15).astype(np.int8)
    return X, y


def update_reservoir(sample_x, sample_y, X, y, seen_before, limit, rng):
    if not len(y):
        return sample_x, sample_y
    total_seen = seen_before + len(y)
    if total_seen <= limit:
        if len(sample_y):
            return (
                pd.concat([sample_x, X], ignore_index=True),
                np.concatenate([sample_y, y]),
            )
        return X.reset_index(drop=True), y.copy()

    keep_old = int(rng.hypergeometric(seen_before, len(y), limit))
    keep_new = limit - keep_old
    old_indices = (
        rng.choice(len(sample_y), size=keep_old, replace=False)
        if keep_old else np.array([], dtype=int)
    )
    new_indices = (
        rng.choice(len(y), size=keep_new, replace=False)
        if keep_new else np.array([], dtype=int)
    )
    pieces = []
    if keep_old:
        pieces.append(sample_x.iloc[old_indices])
    if keep_new:
        pieces.append(X.iloc[new_indices])
    return pd.concat(pieces, ignore_index=True), np.concatenate(
        [sample_y[old_indices], y[new_indices]]
    )


def sample_month(path, limit, seed, on_eligible_chunk=None):
    rng = np.random.default_rng(seed)
    sampled_x = pd.DataFrame(columns=FEATURES)
    sampled_y = np.array([], dtype=np.int8)
    source_rows = 0
    eligible_rows = 0
    delayed_rows = 0

    for raw in pd.read_csv(
        path, usecols=RAW_COLUMNS, chunksize=CHUNK_SIZE, low_memory=False
    ):
        source_rows += len(raw)
        X, y = prepare_chunk(raw)
        if not len(y):
            continue
        if on_eligible_chunk is not None:
            on_eligible_chunk(X, y)
        delayed_rows += int(y.sum())
        sampled_x, sampled_y = update_reservoir(
            sampled_x, sampled_y, X, y, eligible_rows, limit, rng
        )
        eligible_rows += len(y)

    return sampled_x, sampled_y, {
        "file": os.path.basename(path),
        "source_rows": source_rows,
        "eligible_rows": eligible_rows,
        "delayed_rows": delayed_rows,
        "sampled_rows": len(sampled_y),
    }


def iter_eligible_chunks(path):
    for raw in pd.read_csv(
        path, usecols=RAW_COLUMNS, chunksize=CHUNK_SIZE, low_memory=False
    ):
        X, y = prepare_chunk(raw)
        if len(y):
            yield X, y, len(raw)
        else:
            yield None, y, len(raw)


class HistoricalAverageBaseline:
    """Smoothed route/airline/hour average fitted only on training months."""

    def __init__(self, smoothing=BASELINE_SMOOTHING):
        self.smoothing = smoothing
        self.counts = defaultdict(lambda: [0, 0])
        self.total_flights = 0
        self.total_delayed = 0

    def add_training_rows(self, X, y):
        grouped = pd.DataFrame({
            "airline": X["Airline"].astype(str),
            "origin": X["Origin_Airport"].astype(str),
            "destination": X["Destination_Airport"].astype(str),
            "hour": X["Scheduled_Departure_Hour"].astype(int),
            "delayed": y,
        }).groupby(
            ["airline", "origin", "destination", "hour"],
            sort=False,
            observed=True,
        )["delayed"].agg(["sum", "count"]).reset_index()
        for airline, origin, destination, hour, delayed, flights in grouped.itertuples(
            index=False, name=None
        ):
            count = self.counts[(airline, origin, destination, int(hour))]
            count[0] += int(flights)
            count[1] += int(delayed)
        self.total_flights += len(y)
        self.total_delayed += int(y.sum())

    def predict_proba(self, X):
        global_rate = self.total_delayed / self.total_flights
        probabilities = []
        for row in X[
            ["Airline", "Origin_Airport", "Destination_Airport", "Scheduled_Departure_Hour"]
        ].itertuples(index=False, name=None):
            key = (row[0], row[1], row[2], int(row[3]))
            flights, delayed = self.counts.get(key, (0, 0))
            probability = (
                (delayed + self.smoothing * global_rate) / (flights + self.smoothing)
                if flights else global_rate
            )
            probabilities.append(probability)
        return np.asarray(probabilities, dtype=float)


def make_logistic_regression():
    features = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", dtype=np.float32),
            CATEGORICAL_FEATURES,
        ),
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
    ])
    classifier = LogisticRegression(
        solver="saga",
        max_iter=300,
        tol=1e-3,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def make_gradient_boosting():
    classifier = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=120,
        max_leaf_nodes=31,
        min_samples_leaf=100,
        max_bins=255,
        categorical_features=[True] * len(CATEGORICAL_FEATURES)
        + [False] * len(NUMERIC_FEATURES),
        early_stopping=False,
        random_state=RANDOM_SEED,
    )
    return Pipeline([
        ("features", GradientBoostingFeatureEncoder(max_categories=255)),
        ("classifier", classifier),
    ])


def evaluate_estimators(estimators, paths, feature_sample_limit=0):
    probabilities = {name: [] for name in estimators}
    labels = []
    stats = {}
    feature_x = pd.DataFrame(columns=FEATURES)
    feature_y = np.array([], dtype=np.int8)
    feature_seen = 0
    feature_rng = np.random.default_rng(RANDOM_SEED)

    for path in paths:
        month_stats = {
            "file": os.path.basename(path),
            "source_rows": 0,
            "eligible_rows": 0,
        }
        for X, y, source_rows in iter_eligible_chunks(path):
            month_stats["source_rows"] += source_rows
            if X is None:
                continue
            month_stats["eligible_rows"] += len(y)
            labels.append(y)
            for name, estimator in estimators.items():
                score = estimator.predict_proba(X)
                probabilities[name].append(
                    score if isinstance(estimator, HistoricalAverageBaseline)
                    else score[:, 1]
                )
            if feature_sample_limit:
                feature_x, feature_y = update_reservoir(
                    feature_x,
                    feature_y,
                    X,
                    y,
                    feature_seen,
                    feature_sample_limit,
                    feature_rng,
                )
                feature_seen += len(y)
        stats[os.path.basename(path)] = month_stats

    y_all = np.concatenate(labels)
    return (
        y_all,
        {name: np.concatenate(values) for name, values in probabilities.items()},
        stats,
        feature_x,
        feature_y,
    )


def best_f1_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.nanargmax(f1))])


def classification_metrics(y, probability, threshold):
    prediction = probability >= threshold
    return {
        "roc_auc": round(float(roc_auc_score(y, probability)), 6),
        "brier_score": round(float(brier_score_loss(y, probability)), 6),
        "precision": round(float(precision_score(y, prediction, zero_division=0)), 6),
        "recall": round(float(recall_score(y, prediction, zero_division=0)), 6),
        "f1": round(float(f1_score(y, prediction, zero_division=0)), 6),
        "decision_threshold": round(float(threshold), 6),
    }


def probability_bands(y, probability, bands=10):
    order = np.argsort(probability, kind="stable")
    groups = np.array_split(order, min(bands, len(order)))
    result = []
    for index, group in enumerate(groups):
        if not len(group):
            continue
        result.append({
            "band": f"{index + 1:02d}",
            "flights": int(len(group)),
            "predicted_rate": round(float(probability[group].mean()), 6),
            "actual_rate": round(float(y[group].mean()), 6),
        })
    return result


def choose_risk_thresholds(y, probability):
    quantiles = np.arange(0.10, 0.91, 0.05)
    candidates = np.unique(np.quantile(probability, quantiles))
    best = None
    for first_index, low_max in enumerate(candidates[:-1]):
        for medium_max in candidates[first_index + 1:]:
            groups = (
                probability < low_max,
                (probability >= low_max) & (probability < medium_max),
                probability >= medium_max,
            )
            counts = [int(mask.sum()) for mask in groups]
            if min(counts) < max(100, int(len(y) * 0.05)):
                continue
            rates = [float(y[mask].mean()) for mask in groups]
            if rates[0] > rates[1] or rates[1] > rates[2]:
                continue
            balance = sum(abs(count / len(y) - 1 / 3) for count in counts)
            candidate = (balance, -(rates[2] - rates[0]), low_max, medium_max, groups, rates)
            if best is None or candidate[:2] < best[:2]:
                best = candidate

    if best is None:
        low_max, medium_max = np.quantile(probability, [1 / 3, 2 / 3])
        groups = (
            probability < low_max,
            (probability >= low_max) & (probability < medium_max),
            probability >= medium_max,
        )
        rates = [
            float(y[mask].mean()) if mask.any() else None
            for mask in groups
        ]
        monotonic = False
    else:
        _, _, low_max, medium_max, groups, rates = best
        monotonic = True

    names = ("Low", "Medium", "High")
    observed = {}
    for name, mask, rate in zip(names, groups, rates):
        observed[name] = {
            "flights": int(mask.sum()),
            "delay_rate": round(rate, 6) if rate is not None else None,
        }
    return {
        "low_max_probability": round(float(low_max), 6),
        "medium_max_probability": round(float(medium_max), 6),
        "validation_rates": observed,
        "validation_rates_increasing": monotonic,
    }


def save_atomic(path, writer):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
    os.close(descriptor)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def month_paths(dataset):
    expected = [month + ".csv.gz" for month in ALL_MONTHS]
    paths = {
        os.path.basename(path): path
        for path in glob.glob(os.path.join(dataset, "*.csv.gz"))
    }
    missing = [name for name in expected if name not in paths]
    if missing:
        raise ValueError(
            "Missing required BTS months: " + ", ".join(missing)
        )
    return {month: paths[month + ".csv.gz"] for month in ALL_MONTHS}


def format_period(months):
    return f"{months[0]} to {months[-1]}"


def main():
    root = os.path.dirname(__file__)
    parser = argparse.ArgumentParser(
        description="Train SkyCast on the Nov 2025-Oct 2026 BTS records."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=os.path.join(root, "flight_delay_dataset", "bts_recent"),
        help="Directory containing YYYY-MM.csv.gz BTS files.",
    )
    parser.add_argument("--sample-per-month", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", default=os.path.join(root, "model"))
    args = parser.parse_args()
    if args.sample_per_month < 1:
        parser.error("--sample-per-month must be a positive integer.")

    try:
        month_to_path = month_paths(args.dataset)
    except ValueError as error:
        parser.error(str(error))

    train_samples = []
    train_labels = []
    train_stats = []
    baseline = HistoricalAverageBaseline()
    for month in TRAIN_MONTHS:
        X, y, stats = sample_month(
            month_to_path[month],
            args.sample_per_month,
            args.seed,
            on_eligible_chunk=baseline.add_training_rows,
        )
        if len(y) < 2:
            parser.error(f"Not enough eligible records in {month}.")
        train_samples.append(X)
        train_labels.append(y)
        train_stats.append(stats)
        print(
            f"{month}: {stats['source_rows']:,} source; "
            f"{stats['eligible_rows']:,} eligible; sampled {len(y):,}"
        )

    X_train = pd.concat(train_samples, ignore_index=True)
    y_train = np.concatenate(train_labels)
    if y_train.min() == y_train.max():
        parser.error("Training samples do not contain both delay classes.")

    candidates = {
        "logistic_regression": make_logistic_regression(),
        "gradient_boosting": make_gradient_boosting(),
    }
    validation_month_paths = [month_to_path[month] for month in VALIDATION_MONTHS]
    test_month_paths = [month_to_path[month] for month in TEST_MONTHS]

    for name, estimator in candidates.items():
        print(f"Fitting {name} on {len(y_train):,} training samples...")
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            estimator.fit(X_train, y_train)
        for warning in captured:
            print(f"{name} training warning: {warning.message}")

    validation_estimators = {"historical_average": baseline, **candidates}
    y_validation, validation_probabilities, validation_stats, X_validation_sample, y_validation_sample = (
        evaluate_estimators(
            validation_estimators,
            validation_month_paths,
            feature_sample_limit=5_000,
        )
    )
    validation_thresholds = {
        name: best_f1_threshold(y_validation, probabilities)
        for name, probabilities in validation_probabilities.items()
    }
    validation_metrics = {
        name: classification_metrics(
            y_validation, probabilities, validation_thresholds[name]
        )
        for name, probabilities in validation_probabilities.items()
    }

    selected_name = min(
        candidates,
        key=lambda name: (
            validation_metrics[name]["brier_score"],
            -validation_metrics[name]["roc_auc"],
        ),
    )
    selected_validation_probability = validation_probabilities[selected_name]
    risk_thresholds = choose_risk_thresholds(
        y_validation, selected_validation_probability
    )
    chosen_model = candidates[selected_name]

    importance = permutation_importance(
        chosen_model,
        X_validation_sample,
        y_validation_sample,
        scoring="roc_auc",
        n_repeats=3,
        random_state=args.seed,
        n_jobs=-1,
    )
    feature_importance = sorted(
        [
            {
                "name": feature,
                "importance": round(float(value), 6),
                "std": round(float(std), 6),
            }
            for feature, value, std in zip(
                FEATURES, importance.importances_mean, importance.importances_std
            )
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    print(
        f"Selected {selected_name} using validation Brier score "
        f"({validation_metrics[selected_name]['brier_score']:.6f}); "
        "ROC AUC breaks ties."
    )
    test_estimators = {"historical_average": baseline, **candidates}
    y_test, test_probabilities, test_stats, _, _ = evaluate_estimators(
        test_estimators, test_month_paths
    )
    test_metrics = {
        name: classification_metrics(
            y_test, probabilities, validation_thresholds[name]
        )
        for name, probabilities in test_probabilities.items()
    }

    final_samples = list(train_samples)
    final_labels = list(train_labels)
    final_stats = list(train_stats)
    for month in VALIDATION_MONTHS + TEST_MONTHS:
        X, y, stats = sample_month(
            month_to_path[month], args.sample_per_month, args.seed
        )
        expected_eligible = (
            validation_stats if month in VALIDATION_MONTHS else test_stats
        )[month + ".csv.gz"]["eligible_rows"]
        if stats["eligible_rows"] != expected_eligible:
            parser.error(f"Eligible row count changed while rereading {month}.")
        final_samples.append(X)
        final_labels.append(y)
        final_stats.append(stats)

    X_all = pd.concat(final_samples, ignore_index=True)
    y_all = np.concatenate(final_labels)
    print(
        f"Refitting {selected_name} on {len(y_all):,} samples across "
        f"{format_period(ALL_MONTHS)}..."
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        chosen_model.fit(X_all, y_all)
    for warning in captured:
        print(f"Final model training warning: {warning.message}")

    file_stats = {
        item["file"]: item
        for item in final_stats
    }
    ordered_file_stats = [file_stats[month + ".csv.gz"] for month in ALL_MONTHS]
    source_rows = sum(item["source_rows"] for item in ordered_file_stats)
    eligible_rows = sum(item["eligible_rows"] for item in ordered_file_stats)
    numeric_defaults = {
        feature: round(float(pd.to_numeric(X_all[feature]).median()), 4)
        for feature in NUMERIC_FEATURES
    }
    carrier_options = sorted(
        set(X_all["Airline"].astype(str).unique().tolist()) - {"NK"}
    )
    airport_options = sorted(
        set(X_all["Origin_Airport"].astype(str).unique().tolist())
        & set(AIRPORTS)
    )
    destination_options = sorted(
        set(X_all["Destination_Airport"].astype(str).unique().tolist())
        & set(AIRPORTS)
    )
    names = {
        "AA": "American Airlines",
        "AS": "Alaska Airlines",
        "B6": "JetBlue Airways",
        "DL": "Delta Air Lines",
        "F9": "Frontier Airlines",
        "G4": "Allegiant Air",
        "HA": "Hawaiian Airlines",
        "MQ": "Envoy Air",
        "OH": "PSA Airlines",
        "OO": "SkyWest Airlines",
        "UA": "United Airlines",
        "WN": "Southwest Airlines",
        "YX": "Republic Airways",
    }
    model_name = (
        "Schedule-Only Flight Delay Model (Logistic Regression)"
        if selected_name == "logistic_regression"
        else "Schedule-Only Flight Delay Model (Gradient Boosting)"
    )
    selected_test_metrics = test_metrics[selected_name]
    report = {
        "placeholder": False,
        "note": (
            f"Schedule-only model trained from BTS records dated {format_period(ALL_MONTHS)}. "
            "The target is a departure delay of at least 15 minutes; cancelled and invalid "
            "rows are excluded. Live weather and traffic are display-only and are not model inputs."
        ),
        "model": {
            "name": model_name,
            "type": (
                "LogisticRegression"
                if selected_name == "logistic_regression"
                else "HistGradientBoostingClassifier"
            ),
            "features": FEATURES,
            "selected_candidate": selected_name,
            "selection_rule": (
                "Lowest validation Brier score among logistic regression and gradient "
                "boosting; ROC AUC breaks ties. Historical average is a benchmark."
            ),
            "class_weight": None,
            "weather_feature_used": False,
        },
        "features_count": len(FEATURES),
        "target": TARGET,
        "dataset_period": format_period(ALL_MONTHS),
        "train_period": format_period(TRAIN_MONTHS),
        "validation_period": format_period(VALIDATION_MONTHS),
        "test_period": format_period(TEST_MONTHS),
        "train_rows": len(y_all),
        "train_sample_rows": len(y_train),
        "source_rows": source_rows,
        "eligible_rows": eligible_rows,
        "validation_rows": int(len(y_validation)),
        "test_rows": int(len(y_test)),
        "sample_per_month": args.sample_per_month,
        "random_seed": args.seed,
        "data_files": ordered_file_stats,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "metrics": selected_test_metrics,
        "decision_threshold": validation_thresholds[selected_name],
        "risk_thresholds": risk_thresholds,
        "probability_bands": {
            "method": "Equal-count probability deciles.",
            "validation": probability_bands(
                y_validation, selected_validation_probability
            ),
            "test": probability_bands(
                y_test, test_probabilities[selected_name]
            ),
        },
        "baseline": {
            "name": "Smoothed training-only route/airline/hour historical average",
            "training_rows": baseline.total_flights,
            "smoothing_flights": baseline.smoothing,
        },
        "feature_importance": feature_importance,
        "feature_importance_sample_rows": len(y_validation_sample),
        "distance": {
            "method": "Great-circle distance in miles from airport coordinates.",
            "coordinate_source": (
                "Existing airports_us.json plus "
                "https://github.com/davidmegginson/ourairports-data."
            ),
            "unmatched_airport_codes": [],
            "median_imputed_rows": 0,
        },
        "defaults": numeric_defaults,
        "options": {
            "Airline": carrier_options,
            "Origin_Airport": airport_options,
            "Destination_Airport": destination_options,
        },
        "airline_names": names,
    }

    save_atomic(
        os.path.join(args.output, "model.joblib"),
        lambda path: joblib.dump(chosen_model, path),
    )

    def write_report(path):
        with open(path, "w", encoding="utf-8") as output:
            json.dump(report, output, indent=2)

    save_atomic(os.path.join(args.output, "report.json"), write_report)
    print("Validation metrics:", json.dumps(validation_metrics))
    print("Test metrics:", json.dumps(test_metrics))
    print("Validation risk levels:", json.dumps(risk_thresholds))
    print(f"Saved model and report in {args.output}")


if __name__ == "__main__":
    main()
