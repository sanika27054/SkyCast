import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

os.environ["SKYCAST_ENV"] = "test"
os.environ.setdefault("SKYCAST_SECRET_KEY", "skycast-test-key")

import app
import numpy as np
import pandas as pd
from airports import AIRPORT_COORDINATES
from flight_features import (
    FEATURES,
    airport_distance_miles,
    build_prediction_row,
    transform_dataset_rows,
)
from flight_summaries import FlightSummaries
from train_us_model import HistoricalAverageBaseline, prepare_chunk


SUMMARY_COLUMNS = [
    "carrier_code", "origin_airport", "destination_airport",
    "departure_delay", "cancelled_code", "scheduled_departure_dt",
]


def write_recent_rows(data_dir, filename, rows):
    recent_dir = Path(data_dir) / "bts_recent"
    recent_dir.mkdir(parents=True, exist_ok=True)
    path = recent_dir / filename
    pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(
        path, index=False, compression="gzip"
    )
    return path


class SharedLayoutTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_home_uses_shared_layout(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"See the delay", response.data)
        self.assertIn(b"before it happens.", response.data)
        self.assertIn(b"2025-11", response.data)
        self.assertIn(b"static/base.css", response.data)
        self.assertIn(b"static/base.js", response.data)

    def test_navigation_links_to_implemented_pages(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'href="/"', response.data)
        self.assertIn(b'href="/predict"', response.data)
        self.assertIn(b'href="/airports"', response.data)
        self.assertIn(b'href="/trends"', response.data)
        self.assertIn(b'href="/model"', response.data)

    def test_guest_auth_and_history_controls_remain_available(self):
        response = self.client.get("/")

        self.assertIn(b'id="history-open"', response.data)
        self.assertIn(b'id="sign-in-open"', response.data)
        self.assertIn(b'id="auth-form"', response.data)
        self.assertIn(b"Continue with Google", response.data)
        self.assertIn(b"CREATE ACCOUNT", response.data)
        self.assertIn(b"LOG IN", response.data)
        self.assertNotIn(b"SIGN IN", response.data)

    def test_root_service_worker_and_manifest_icons_are_served(self):
        worker = self.client.get("/sw.js")
        manifest = self.client.get("/static/manifest.json")
        icon = self.client.get("/static/app-icon.svg")

        self.assertEqual(worker.status_code, 200)
        self.assertEqual(worker.headers["Service-Worker-Allowed"], "/")
        self.assertIn("javascript", worker.content_type)
        self.assertIn(b"/api/", worker.data)
        self.assertEqual(manifest.status_code, 200)
        self.assertIn(b"/static/app-icon.svg", manifest.data)
        self.assertEqual(icon.status_code, 200)
        worker.close()
        manifest.close()
        icon.close()


class SecretKeyConfigurationTests(unittest.TestCase):
    def test_non_development_requires_a_configured_secret(self):
        with patch.dict(os.environ, {"SKYCAST_ENV": "production"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SKYCAST_SECRET_KEY"):
                app.configured_secret_key()

    def test_local_development_may_use_the_development_secret(self):
        with patch.dict(os.environ, {"SKYCAST_ENV": "development"}, clear=True):
            self.assertEqual(
                app.configured_secret_key(), "skycast-local-development-only"
            )


class GoogleAuthTests(unittest.TestCase):
    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    def setUp(self):
        self.client = app.app.test_client()
        self.original_db_path = app.DB_PATH
        self.original_client_id = app.GOOGLE_CLIENT_ID
        self.original_client_secret = app.GOOGLE_CLIENT_SECRET
        self.tempdir = tempfile.TemporaryDirectory()
        app.DB_PATH = str(Path(self.tempdir.name) / "google-auth.sqlite")
        app.GOOGLE_CLIENT_ID = "test-client-id"
        app.GOOGLE_CLIENT_SECRET = "test-client-secret"
        app.init_db()

    def tearDown(self):
        app.DB_PATH = self.original_db_path
        app.GOOGLE_CLIENT_ID = self.original_client_id
        app.GOOGLE_CLIENT_SECRET = self.original_client_secret
        self.tempdir.cleanup()

    def test_google_sign_in_creates_a_verified_account(self):
        start = self.client.get("/auth/google")
        self.assertEqual(start.status_code, 302)
        self.assertIn("accounts.google.com", start.headers["Location"])
        with self.client.session_transaction() as browser_session:
            oauth = browser_session["google_oauth"]

        token = self.Response({"id_token": "verified-token"})
        identity = self.Response({
            "aud": app.GOOGLE_CLIENT_ID,
            "iss": "https://accounts.google.com",
            "nonce": oauth["nonce"],
            "email_verified": "true",
            "sub": "google-user-123",
            "email": "pilot@example.com",
            "name": "Sky Pilot",
        })
        with patch.object(app.requests, "post", return_value=token) as exchange, patch.object(
            app.requests, "get", return_value=identity
        ):
            callback = self.client.get(
                "/auth/google/callback",
                query_string={"state": oauth["state"], "code": "authorization-code"},
            )

        self.assertEqual(callback.status_code, 302)
        self.assertEqual(callback.headers["Location"], "/")
        self.assertEqual(exchange.call_args.kwargs["data"]["code_verifier"], oauth["verifier"])
        with app.db() as conn:
            user = conn.execute(
                "SELECT name, email, google_sub FROM users WHERE email = ?",
                ("pilot@example.com",),
            ).fetchone()
        self.assertEqual(user["google_sub"], "google-user-123")
        self.assertEqual(user["name"], "Sky Pilot")

    def test_google_login_requires_configured_credentials(self):
        app.GOOGLE_CLIENT_ID = ""

        response = self.client.get("/auth/google")

        self.assertEqual(response.status_code, 302)
        self.assertIn("auth_error=google_unavailable", response.headers["Location"])


class PredictionPageTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_predict_get_renders_the_existing_flight_inputs(self):
        response = self.client.get("/predict")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="predict-form"', response.data)
        self.assertIn(b'id="probability-flap"', response.data)
        self.assertIn(b'id="historical-rate"', response.data)
        self.assertIn(b"Live weather and traffic are display-only", response.data)
        self.assertNotIn(b"Spirit Airlines", response.data)


class ScheduleFeatureTests(unittest.TestCase):
    def test_prediction_features_are_schedule_only_and_normalize_djt(self):
        flight = {
            "airline": "dl",
            "origin": "djt",
            "destination": "lax",
            "date": "2026-10-03",
            "time": "08:15",
        }
        row = build_prediction_row(flight)

        self.assertEqual(list(row), FEATURES)
        self.assertEqual(row["Origin_Airport"], "PBI")
        self.assertEqual(
            row["Distance_Miles"], airport_distance_miles("PBI", "LAX")
        )
        self.assertNotIn("Weather", row)

    def test_all_bts_airports_missing_from_live_catalog_have_coordinates(self):
        missing_codes = {
            "BIH", "CLD", "DDC", "DEC", "FMN", "FOD", "GUF", "HEZ", "JST",
            "LAF", "LNS", "MCW", "MGW", "MWA", "RIW", "SHR", "VCT", "VRB",
        }

        self.assertTrue(missing_codes.issubset(AIRPORT_COORDINATES))
        self.assertTrue(all(airport_distance_miles(code, "ATL") > 0 for code in missing_codes))

    def test_training_target_excludes_cancelled_flights(self):
        raw = pd.DataFrame([
            ["DL", "ATL", "LAX", 15, "N", "2026-07-01 08:00:00"],
            ["DL", "ATL", "LAX", 45, "Y", "2026-07-01 08:15:00"],
            ["DL", "ATL", "LAX", 14, "N", "2026-07-01 08:30:00"],
        ], columns=SUMMARY_COLUMNS)

        features, labels = prepare_chunk(raw)

        self.assertEqual(list(features.columns), FEATURES)
        self.assertEqual(labels.tolist(), [1, 0])

    def test_historical_baseline_uses_only_rows_added_as_training_data(self):
        raw = pd.DataFrame([
            ["DL", "ATL", "LAX", 20, "N", "2026-06-01 08:00:00"],
            ["DL", "ATL", "LAX", 0, "N", "2026-06-02 08:30:00"],
        ], columns=SUMMARY_COLUMNS)
        features, labels = prepare_chunk(raw)
        baseline = HistoricalAverageBaseline(smoothing=0)
        baseline.add_training_rows(features, labels)

        self.assertEqual(baseline.total_flights, 2)
        self.assertEqual(baseline.total_delayed, 1)
        self.assertEqual(baseline.predict_proba(features).tolist(), [0.5, 0.5])


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_prediction_rejects_non_string_fields_with_400(self):
        for key, value in (("origin", 123), ("airline", None), ("date", True), ("time", 8)):
            with self.subTest(key=key):
                payload = {
                    "origin": "ATL",
                    "destination": "LAX",
                    "airline": "DL",
                    "date": "2026-10-10",
                    "time": "08:00",
                }
                payload[key] = value
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 400)

    def test_prediction_rejects_non_object_json_with_400(self):
        response = self.client.post("/predict", json=["ATL", "LAX"])

        self.assertEqual(response.status_code, 400)

    def test_prediction_passes_only_schedule_features_to_model(self):
        live_data = {
            "weather": {"condition": "Rain"},
            "congestion": 6.0,
            "flights": {"aircraft_count": 10, "airborne_count": 8},
            "note": "",
        }
        payload = {
            "origin": "DJT",
            "destination": "LAX",
            "airline": "DL",
            "date": "2026-10-10",
            "time": "08:15",
        }
        with patch.object(app, "get_live", return_value=live_data) as get_live, patch.object(
            app.model, "predict_proba", return_value=np.array([[0.4, 0.6]])
        ) as predict_proba:
            response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(get_live.call_args.args[0], "PBI")
        model_features = predict_proba.call_args.args[0]
        self.assertEqual(model_features.columns.tolist(), FEATURES)
        self.assertEqual(model_features.iloc[0]["Origin_Airport"], "PBI")
        self.assertIn("weather", response.get_json())

    def test_compare_times_rejects_bad_field_types(self):
        response = self.client.post("/api/compare-times", json={
            "origin": "ATL",
            "destination": "LAX",
            "airline": ["DL"],
            "date": "2026-10-10",
        })

        self.assertEqual(response.status_code, 400)

    def test_compare_times_scores_each_schedule_without_live_weather(self):
        with patch.object(
            app.model, "predict_proba", return_value=np.array([[0.4, 0.6]])
        ) as predict_proba, patch.object(
            app, "get_live", side_effect=AssertionError("comparison must not fetch live data")
        ):
            response = self.client.post("/api/compare-times", json={
                "origin": "ATL",
                "destination": "LAX",
                "airline": "DL",
                "date": "2026-10-10",
            })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["items"]), 6)
        self.assertEqual(predict_proba.call_count, 6)

    def test_batch_accepts_normalized_schedule_rows_and_uses_validation_cutoff(self):
        csv_data = (
            "carrier_code,origin_airport,destination_airport,scheduled_departure_dt\n"
            "DL,DJT,LAX,2026-10-10 08:15:00\n"
        )
        upload = BytesIO(csv_data.encode("utf-8"))
        with patch.object(
            app.model, "predict_proba", return_value=np.array([[0.4, 0.6]])
        ) as predict_proba:
            response = self.client.post(
                "/batch",
                data={"file": (upload, "flights.csv")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        result = pd.read_csv(BytesIO(response.data))
        self.assertEqual(result.loc[0, "origin_airport"], "PBI")
        self.assertIn("Risk_Level", result.columns)
        self.assertEqual(
            predict_proba.call_args.args[0].columns.tolist(), FEATURES
        )

    def test_batch_rejects_unsupported_airlines(self):
        upload = BytesIO(
            b"carrier_code,origin_airport,destination_airport,scheduled_departure_dt\n"
            b"NK,ATL,LAX,2026-10-10 08:15:00\n"
        )
        response = self.client.post(
            "/batch",
            data={"file": (upload, "flights.csv")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)


class SaveSearchValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.payload = {
            "origin": "ATL",
            "destination": "LAX",
            "airline": "DL",
            "date": "2026-10-10",
            "time": "08:00",
            "probability": 23.5,
            "risk": "Medium",
        }

    def test_rejects_invalid_probability_and_risk_before_authentication(self):
        invalid_values = [
            ("probability", True),
            ("probability", float("nan")),
            ("probability", 101),
            ("probability", "23.5"),
            ("risk", "Severe"),
            ("risk", ["Medium"]),
        ]
        for key, value in invalid_values:
            with self.subTest(key=key, value=value):
                payload = {**self.payload, key: value}
                response = self.client.post("/api/save-search", json=payload)
                self.assertEqual(response.status_code, 400)

    def test_valid_search_still_requires_authentication(self):
        response = self.client.post("/api/save-search", json=self.payload)

        self.assertEqual(response.status_code, 401)

    def test_rejects_invalid_flight_fields(self):
        response = self.client.post(
            "/api/save-search", json={**self.payload, "origin": ["ATL"]}
        )

        self.assertEqual(response.status_code, 400)


class AirportPageTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_airports_page_loads_map_and_airline_views(self):
        response = self.client.get("/airports")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="airport-map"', response.data)
        self.assertIn(b'id="airline-view"', response.data)
        self.assertIn(b'id="map-route-toggle"', response.data)
        self.assertIn(b'id="map-fullscreen"', response.data)
        self.assertIn(b'id="map-fullscreen-exit"', response.data)
        self.assertIn(b"leaflet", response.data.lower())


class TrendsPageTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_trends_page_has_filters_and_chart_regions(self):
        response = self.client.get("/trends")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="trend-airport"', response.data)
        self.assertIn(b'id="hour-chart"', response.data)
        self.assertIn(b'id="weekday-chart"', response.data)
        self.assertIn(b'id="month-chart"', response.data)


class ModelPageTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_model_page_reports_time_split_metrics_and_probability_bands(self):
        response = self.client.get("/model")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"TIME-BASED EVALUATION", response.data)
        self.assertIn(b"Brier score", response.data)
        self.assertIn(b"BASELINE COMPARISON", response.data)
        self.assertIn(b"Probability decile", response.data)
        self.assertIn(b"Live weather and traffic are display-only", response.data)

    def test_model_feature_importance_covers_each_reported_input(self):
        features = app.model_feature_importance()

        self.assertEqual(len(features), app.report["features_count"])
        self.assertEqual(
            {item["name"] for item in features},
            set(app.report["model"]["features"]),
        )
        self.assertTrue(all("importance" in item for item in features))


class HistoricalRateEndpointTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()
        self.tempdir = tempfile.TemporaryDirectory()
        self.original_provider = app.summary_provider
        app.summary_provider = FlightSummaries(self.tempdir.name, chunk_size=2)
        rows = [
            ["DL", "ATL", "LAX", "20", "N", "2025-11-01 08:15:00"],
            ["DL", "ATL", "LAX", "0", "N", "2025-11-02 08:45:00"],
            ["DL", "ATL", "LAX", "90", "Y", "2025-11-02 08:45:00"],
            ["DL", "ATL", "LAX", "30", "N", "2025-11-02 09:00:00"],
            ["MQ", "ATL", "LAX", "30", "N", "2025-11-03 08:00:00"],
        ]
        write_recent_rows(self.tempdir.name, "2025-11.csv.gz", rows)

    def tearDown(self):
        app.summary_provider = self.original_provider
        self.tempdir.cleanup()

    def test_rate_uses_exact_route_airline_hour_and_excludes_cancelled_rows(self):
        response = self.client.get(
            "/api/historical-rate",
            query_string={"origin": "ATL", "destination": "LAX", "airline": "DL", "hour": "8"},
        )

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["flights"], 2)
        self.assertEqual(result["delayed"], 1)
        self.assertEqual(result["delay_rate"], 0.5)

    def test_rate_rejects_invalid_hours(self):
        response = self.client.get(
            "/api/historical-rate",
            query_string={"origin": "ATL", "destination": "LAX", "airline": "DL", "hour": "24"},
        )

        self.assertEqual(response.status_code, 400)

    def test_rate_accepts_airline_present_only_in_recent_summaries(self):
        self.assertIn("MQ", app.report["options"].get("Airline", []))

        response = self.client.get(
            "/api/historical-rate",
            query_string={"origin": "ATL", "destination": "LAX", "airline": "MQ", "hour": "8"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["flights"], 1)


class OverviewSummaryEndpointTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()
        self.tempdir = tempfile.TemporaryDirectory()
        self.original_provider = app.summary_provider
        app.summary_provider = FlightSummaries(self.tempdir.name, chunk_size=2)
        write_recent_rows(self.tempdir.name, "2025-11.csv.gz", [
            ["DL", "ATL", "LAX", "20", "N", "2025-11-01 08:15:00"],
            ["DL", "ATL", "LAX", "0", "N", "2025-11-02 08:45:00"],
            ["DL", "ATL", "LAX", "90", "Y", "2025-11-03 08:45:00"],
            ["MQ", "ATL", "LAX", "0", "N", "2025-11-04 08:00:00"],
        ])
        write_recent_rows(self.tempdir.name, "2025-12.csv.gz", [
            ["AA", "JFK", "ORD", "0", "N", "2025-12-02 09:00:00"],
        ])

    def tearDown(self):
        app.summary_provider = self.original_provider
        self.tempdir.cleanup()

    def test_overview_reports_observed_rates_and_period(self):
        response = self.client.get("/api/summary/overview")

        self.assertEqual(response.status_code, 200)
        summary = response.get_json()
        self.assertEqual(summary["period"], "2025-11 to 2025-12")
        self.assertEqual(summary["source_rows"], 5)
        self.assertEqual(summary["flights"], 4)
        self.assertEqual(summary["delayed"], 1)
        self.assertEqual(summary["delay_rate"], 1 / 4)
        self.assertEqual(summary["airlines"][0]["airline"], "AA")
        self.assertEqual(summary["airlines"][-1]["airline"], "DL")
        self.assertEqual(summary["airline_names"]["MQ"], "Envoy Air")
        self.assertEqual(summary["airline_names"]["OH"], "PSA Airlines")
        self.assertEqual(summary["airline_names"]["OO"], "SkyWest Airlines")
        self.assertEqual(summary["airline_names"]["YX"], "Republic Airways")
        self.assertEqual(summary["model"]["training_rows"], app.report["train_rows"])

    def test_summary_cache_reuses_aggregates_for_unchanged_files(self):
        cache_path = Path(self.tempdir.name) / "summary-cache.json.gz"
        first = FlightSummaries(self.tempdir.name, chunk_size=2, cache_path=str(cache_path)).overview()
        for source in (Path(self.tempdir.name) / "bts_recent").glob("*.csv.gz"):
            stat = source.stat()
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))

        with patch("flight_summaries.pd.read_csv", side_effect=AssertionError("unexpected CSV scan")):
            second = FlightSummaries(self.tempdir.name, cache_path=str(cache_path)).overview()

        self.assertTrue(cache_path.is_file())
        self.assertEqual(second, first)

    def test_summary_uses_only_recent_bts_files_and_normalizes_existing_djt_rows(self):
        with tempfile.TemporaryDirectory() as data_dir:
            pd.DataFrame([{
                "carrier_code": "DL",
                "origin_airport": "ATL",
                "destination_airport": "LAX",
                "departure_delay": 0,
                "cancelled_code": "N",
                "scheduled_departure_dt": "2019-05-03 08:15:00",
            }], columns=SUMMARY_COLUMNS).to_csv(
                Path(data_dir) / "05-2019.csv", index=False
            )
            write_recent_rows(data_dir, "2026-08.csv.gz", [
                ["DL", "djt", "LAX", "18", "N", "2026-08-03 08:15:00"],
            ])

            provider = FlightSummaries(data_dir, chunk_size=2)
            overview = provider.overview()
            airport = provider.airport("PBI")
            route = provider.route_rate("PBI", "LAX", "DL", 8)

        self.assertEqual(overview["period"], "2026-08")
        self.assertEqual(overview["flights"], 1)
        self.assertEqual(airport["flights"], 1)
        self.assertEqual(route["flights"], 1)

    def test_prebuilt_cache_loads_without_csv_sources(self):
        cache_path = Path(self.tempdir.name) / "summary-cache.json.gz"
        first = FlightSummaries(
            self.tempdir.name, chunk_size=2, cache_path=str(cache_path)
        ).overview()
        for source in (Path(self.tempdir.name) / "bts_recent").glob("*.csv.gz"):
            source.unlink()

        with patch("flight_summaries.pd.read_csv", side_effect=AssertionError("unexpected CSV scan")):
            cached = FlightSummaries(
                self.tempdir.name, cache_path=str(cache_path)
            ).overview()

        self.assertEqual(cached, first)

    def test_airport_summary_reports_hourly_rates_and_routes(self):
        response = self.client.get("/api/summary/airport/ATL")

        self.assertEqual(response.status_code, 200)
        summary = response.get_json()
        self.assertEqual(summary["flights"], 3)
        self.assertEqual(summary["delayed"], 1)
        self.assertEqual(summary["hourly"][8]["flights"], 3)
        self.assertEqual(summary["most_delayed_routes"], [])

    def test_airport_routes_require_at_least_100_flights(self):
        with tempfile.TemporaryDirectory() as data_dir:
            rows = [
                ["DL", "ATL", "LAX", 0, "N", f"2026-01-01 {index % 24:02d}:00:00"]
                for index in range(100)
            ]
            rows.extend(
                ["DL", "ATL", "BOS", 45, "N", f"2026-01-02 {index % 24:02d}:00:00"]
                for index in range(99)
            )
            write_recent_rows(data_dir, "2026-01.csv.gz", rows)

            routes = FlightSummaries(data_dir).airport("ATL")["most_delayed_routes"]

        self.assertEqual([route["destination"] for route in routes], ["LAX"])
        self.assertEqual(routes[0]["flights"], 100)

    def test_airline_endpoint_returns_ranked_observed_rates(self):
        response = self.client.get("/api/summary/airlines")

        self.assertEqual(response.status_code, 200)
        summary = response.get_json()
        self.assertEqual(summary["airlines"][0]["airline"], "AA")
        self.assertEqual(summary["airlines"][-1]["airline"], "DL")

    def test_airport_summary_rejects_unknown_code(self):
        response = self.client.get("/api/summary/airport/XXX")

        self.assertEqual(response.status_code, 404)

    def test_trends_apply_airport_and_airline_filters(self):
        response = self.client.get(
            "/api/summary/trends",
            query_string={"airport": "ATL", "airline": "DL"},
        )

        self.assertEqual(response.status_code, 200)
        trends = response.get_json()
        self.assertEqual(trends["hours"][8]["flights"], 2)
        self.assertEqual(trends["hours"][8]["delay_rate"], 0.5)
        self.assertEqual(trends["weekdays"][5]["flights"], 1)
        november = next(item for item in trends["months"] if item["month"] == 11)
        self.assertEqual(november["flights"], 2)

    def test_trends_accept_airline_present_only_in_recent_summaries(self):
        response = self.client.get(
            "/api/summary/trends", query_string={"airport": "ATL", "airline": "MQ"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["hours"][8]["flights"], 1)

    def test_trends_reject_unsupported_airline(self):
        response = self.client.get("/api/summary/trends", query_string={"airline": "ZZ"})

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
