"""Flask app: schedule-only flight delay predictions with live context."""
import base64
import hashlib
import hmac
import io
import json
import math
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import requests
from airports import AIRPORTS, AIRPORT_COORDINATES, label, normalize_airport_code
from flask import (
    Flask, abort, jsonify, redirect, render_template, request, send_file,
    send_from_directory, session, url_for,
)
from flight_features import build_prediction_row, transform_dataset_rows
from flight_summaries import FlightSummaries
from live import get_live
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)


def configured_secret_key():
    secret = os.environ.get("SKYCAST_SECRET_KEY", "").strip()
    if secret:
        return secret
    environment = os.environ.get("SKYCAST_ENV", "").strip().lower()
    if environment in {"development", "test"} or (
        not environment and __name__ == "__main__"
    ):
        return "skycast-local-development-only"
    raise RuntimeError(
        "SKYCAST_SECRET_KEY is required outside local development."
    )


app.secret_key = configured_secret_key()
DB_PATH = os.environ.get("SKYCAST_DB_PATH", "skycast.db")
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.environ.get("GOOGLE_REDIRECT_URI", "")
model = joblib.load("model/model.joblib")
report = json.load(open("model/report.json"))
_SUMMARY_AIRLINE_NAMES = {
    "MQ": "Envoy Air",
    "OH": "PSA Airlines",
    "OO": "SkyWest Airlines",
    "YX": "Republic Airways",
}
summary_provider = FlightSummaries(
    cache_path=os.path.join(os.path.dirname(__file__), "model", "flight_summaries.json.gz")
)


def summary_airline_names():
    return {**report.get("airline_names", {}), **_SUMMARY_AIRLINE_NAMES}


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS searched_flights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                origin TEXT NOT NULL,
                destination TEXT NOT NULL,
                airline TEXT NOT NULL,
                flight_date TEXT NOT NULL,
                flight_time TEXT NOT NULL,
                probability REAL NOT NULL,
                risk TEXT NOT NULL,
                searched_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )"""
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if "google_sub" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN google_sub TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub "
            "ON users(google_sub) WHERE google_sub IS NOT NULL"
        )


init_db()


def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    with db() as conn:
        return conn.execute(
            "SELECT id, name, email FROM users WHERE id = ?", (user_id,)
        ).fetchone()


def risk_label(probability):
    thresholds = report["risk_thresholds"]
    if probability < thresholds["low_max_probability"]:
        return "Low"
    if probability < thresholds["medium_max_probability"]:
        return "Medium"
    return "High"


def page_context():
    summary = summary_provider.overview()
    summary_airports = set(summary_provider.airport_codes())
    airports = [(c, label(c)) for c in sorted(AIRPORTS, key=label)]
    airport_points = [
        {
            "code": code,
            "city": city,
            "lat": lat,
            "lon": lon,
            "x": round((lon + 125) * 1000 / 59, 2),
            "y": round((50 - lat) * 520 / 26, 2),
        }
        for code, (_, city, lat, lon, _) in AIRPORTS.items()
        if code in summary_airports
        and -125 <= lon <= -66
        and 24 <= lat <= 50
    ]
    now = datetime.now(ZoneInfo(AIRPORTS["ATL"][4]))
    return {
        "r": report,
        "airline_names": summary_airline_names(),
        "airports": airports,
        "airport_points": airport_points,
        "airlines": report["options"].get("Airline", []),
        "summary_airlines": [item["airline"] for item in summary["airlines"]],
        "now_date": now.date().isoformat(),
        "now_time": now.strftime("%H:%M"),
        "user": current_user(),
        "navigation": [
            {"code": "OV", "label": "Overview", "href": "/"},
            {"code": "PR", "label": "Predict", "short_label": "Predict", "href": "/predict"},
            {"code": "AP", "label": "Airports", "href": "/airports"},
            {"code": "TR", "label": "Trends", "href": "/trends"},
            {"code": "MD", "label": "Model", "href": "/model"},
        ],
        "data_period": summary["period"] or "PERIOD UNAVAILABLE",
    }


def model_feature_importance():
    return sorted(
        report["feature_importance"],
        key=lambda row: row["importance"],
        reverse=True,
    )


@app.route("/")
def home():
    return render_template("index.html", **page_context())


@app.route("/sw.js")
def service_worker():
    response = send_from_directory(
        app.static_folder, "sw.js", mimetype="application/javascript"
    )
    response.headers["Service-Worker-Allowed"] = "/"
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.route("/airports")
def airports_page():
    return render_template("airports.html", **page_context())


@app.route("/trends")
def trends_page():
    return render_template("trends.html", **page_context())


@app.route("/model")
def model_page():
    context = page_context()
    context["feature_importance"] = model_feature_importance()
    context["model_comparison"] = [
        {
            "name": name.replace("_", " ").title(),
            "validation": report["validation_metrics"][name],
            "test": report["test_metrics"][name],
        }
        for name in report["test_metrics"]
    ]
    context["validation_bands"] = report["probability_bands"]["validation"]
    context["test_bands"] = report["probability_bands"]["test"]
    context["risk_levels"] = report["risk_thresholds"]["validation_rates"]
    return render_template("model.html", **context)


@app.route("/auth/signup", methods=["POST"])
def signup():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if len(name) < 2:
        return jsonify(error="Please enter your name."), 400
    if "@" not in email or "." not in email:
        return jsonify(error="Please enter a valid email address."), 400
    if len(password) < 8:
        return jsonify(error="Password must be at least 8 characters."), 400
    with db() as conn:
        if conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone():
            return jsonify(error="An account with this email already exists."), 409
        cursor = conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name, email, generate_password_hash(password), datetime.now(timezone.utc).isoformat()),
        )
        user_id = cursor.lastrowid
    session["user_id"] = user_id
    return jsonify(ok=True, name=name)


@app.route("/auth/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    with db() as conn:
        user = conn.execute(
            "SELECT id, name, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify(error="Invalid email or password."), 401
    session["user_id"] = user["id"]
    return jsonify(ok=True, name=user["name"])


def google_redirect_uri():
    return GOOGLE_REDIRECT_URI or request.url_root.rstrip("/") + "/auth/google/callback"


@app.route("/auth/google")
def google_login():
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        return redirect(url_for("home", auth_error="google_unavailable"))

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    session["google_oauth"] = {"state": state, "nonce": nonce, "verifier": verifier}
    query = urlencode({
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": google_redirect_uri(),
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    return redirect("https://accounts.google.com/o/oauth2/v2/auth?" + query)


@app.route("/auth/google/callback")
def google_callback():
    oauth_state = session.pop("google_oauth", None)
    if request.args.get("error"):
        return redirect(url_for("home", auth_error="google_cancelled"))
    if not oauth_state or not hmac.compare_digest(
        str(oauth_state.get("state", "")), request.args.get("state", "")
    ):
        return redirect(url_for("home", auth_error="google_failed"))
    if not request.args.get("code") or not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        return redirect(url_for("home", auth_error="google_failed"))

    try:
        token_response = requests.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": request.args["code"],
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "redirect_uri": google_redirect_uri(),
                "grant_type": "authorization_code",
                "code_verifier": oauth_state["verifier"],
            },
            timeout=10,
        )
        token_response.raise_for_status()
        token = token_response.json().get("id_token")
        if not token:
            return redirect(url_for("home", auth_error="google_failed"))
        identity_response = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": token},
            timeout=10,
        )
        identity_response.raise_for_status()
        identity = identity_response.json()
    except (requests.RequestException, ValueError) as error:
        app.logger.warning("Google sign-in could not be verified: %s", error)
        return redirect(url_for("home", auth_error="google_failed"))

    if (
        identity.get("aud") != GOOGLE_CLIENT_ID
        or identity.get("iss") not in ("accounts.google.com", "https://accounts.google.com")
        or identity.get("nonce") != oauth_state["nonce"]
        or str(identity.get("email_verified", "")).lower() != "true"
        or not identity.get("sub")
        or not identity.get("email")
    ):
        return redirect(url_for("home", auth_error="google_failed"))

    email = identity["email"].strip().lower()
    name = (identity.get("name") or email.split("@", 1)[0]).strip()
    with db() as conn:
        user = conn.execute(
            "SELECT id, name FROM users WHERE google_sub = ?", (identity["sub"],)
        ).fetchone()
        if user is None:
            user = conn.execute(
                "SELECT id, name, google_sub FROM users WHERE email = ?", (email,)
            ).fetchone()
            if user:
                if user["google_sub"] and user["google_sub"] != identity["sub"]:
                    return redirect(url_for("home", auth_error="google_failed"))
                conn.execute(
                    "UPDATE users SET google_sub = ? WHERE id = ?",
                    (identity["sub"], user["id"]),
                )
            else:
                cursor = conn.execute(
                    "INSERT INTO users (name, email, password_hash, created_at, google_sub) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        name or email,
                        email,
                        generate_password_hash(secrets.token_urlsafe(48)),
                        datetime.now(timezone.utc).isoformat(),
                        identity["sub"],
                    ),
                )
                user = {"id": cursor.lastrowid}
    session.clear()
    session["user_id"] = user["id"]
    return redirect(url_for("home"))


@app.route("/auth/logout", methods=["POST"])
def logout():
    session.pop("user_id", None)
    return jsonify(ok=True)


@app.route("/api/me")
def me():
    user = current_user()
    return jsonify(user={"id": user["id"], "name": user["name"], "email": user["email"]} if user else None)


@app.route("/api/history")
def history():
    user = current_user()
    if not user:
        return jsonify(error="Log in to view saved searches."), 401
    with db() as conn:
        rows = conn.execute(
            """SELECT id, origin, destination, airline, flight_date, flight_time,
                      probability, risk, searched_at
               FROM searched_flights WHERE user_id = ?
               ORDER BY searched_at DESC LIMIT 20""",
            (user["id"],),
        ).fetchall()
    return jsonify(items=[dict(row) for row in rows])


@app.route("/live/<code>")
def live(code):
    code = code.upper()
    if code not in AIRPORTS:
        abort(404)
    return jsonify(get_live(code))


def validate_flight_payload(payload, include_time=True):
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    required = ["origin", "destination", "airline", "date"]
    if include_time:
        required.append("time")
    for key in required:
        value = payload.get(key)
        if not isinstance(value, str):
            return None, f"{key.capitalize()} must be a string."
        if not value.strip():
            return None, f"Please provide {key.replace('_', ' ')}."

    origin = normalize_airport_code(payload["origin"])
    destination = normalize_airport_code(payload["destination"])
    airline = payload["airline"].strip().upper()
    flight_date = payload["date"].strip()
    if origin not in AIRPORT_COORDINATES or destination not in AIRPORT_COORDINATES:
        return None, "Please choose a supported airport with known coordinates."
    if origin == destination:
        return None, "Origin and destination must be different."
    if airline not in report["options"].get("Airline", []):
        return None, "Please choose a supported airline."
    try:
        parsed_date = date.fromisoformat(flight_date)
    except ValueError:
        return None, "Please enter a valid departure date."
    if parsed_date.isoformat() != flight_date:
        return None, "Please enter a valid departure date."

    flight = {
        "origin": origin,
        "destination": destination,
        "airline": airline,
        "date": flight_date,
    }
    if include_time:
        time_text = payload["time"].strip()
        try:
            parsed_time = datetime.strptime(time_text, "%H:%M")
        except ValueError:
            return None, "Please enter a valid departure time."
        if parsed_time.strftime("%H:%M") != time_text:
            return None, "Please enter a valid departure time."
        flight["time"] = time_text
    return flight, None


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", **page_context())

    flight, error = validate_flight_payload(request.get_json(silent=True))
    if error:
        return jsonify(error=error), 400

    live_data = (
        get_live(flight["origin"])
        if flight["origin"] in AIRPORTS
        else {
            "weather": None,
            "congestion": None,
            "flights": None,
            "note": "Live weather and traffic are unavailable for this airport.",
        }
    )
    row = build_prediction_row(flight)
    try:
        p = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
    except Exception:
        app.logger.exception("Schedule-only model prediction failed.")
        return jsonify(error="Prediction failed. Check the model files."), 500

    return jsonify(
        probability=round(p * 100, 1),
        risk=risk_label(p),
        delayed=p >= report["decision_threshold"],
        congestion=live_data.get("congestion"),
        weather=live_data.get("weather"),
        flights=live_data.get("flights"),
        live_note=live_data.get("note"),
    )


@app.route("/api/historical-rate")
def historical_rate():
    origin = (request.args.get("origin") or "").strip().upper()
    destination = (request.args.get("destination") or "").strip().upper()
    airline = (request.args.get("airline") or "").strip().upper()
    hour_text = request.args.get("hour", "")
    if origin not in AIRPORTS or destination not in AIRPORTS:
        return jsonify(error="Choose supported U.S. airports."), 400
    if airline not in summary_provider.airline_codes():
        return jsonify(error="Choose a supported airline."), 400
    if not hour_text.isdigit() or not 0 <= int(hour_text) <= 23:
        return jsonify(error="Departure hour must be between 0 and 23."), 400
    return jsonify(summary_provider.route_rate(origin, destination, airline, int(hour_text)))


@app.route("/api/summary/overview")
def overview_summary():
    summary = summary_provider.overview()
    summary["airline_names"] = summary_airline_names()
    summary["model"] = {
        "name": report["model"]["name"],
        "training_rows": report["train_rows"],
        "sampled_per_month": [item["sampled_rows"] for item in report["data_files"]],
        "validation_rows": report["validation_rows"],
        "validation_period": report["validation_period"],
    }
    return jsonify(summary)


@app.route("/api/summary/airport/<code>")
def airport_summary(code):
    code = code.strip().upper()
    if code not in AIRPORTS:
        return jsonify(error="Choose a supported U.S. airport."), 404
    summary = summary_provider.airport(code)
    summary["city"] = AIRPORTS[code][1]
    return jsonify(summary)


@app.route("/api/summary/airlines")
def airline_summary():
    summary = summary_provider.overview()
    return jsonify(
        period=summary["period"],
        airlines=summary["airlines"],
        airline_names=summary_airline_names(),
        sampled=summary["sampled"],
    )


@app.route("/api/summary/trends")
def trends_summary():
    airport = (request.args.get("airport") or "").strip().upper()
    airline = (request.args.get("airline") or "").strip().upper()
    if airport and airport not in AIRPORTS:
        return jsonify(error="Choose a supported U.S. airport."), 400
    if airline and airline not in summary_provider.airline_codes():
        return jsonify(error="Choose a supported airline."), 400
    return jsonify(summary_provider.trends(airport or None, airline or None))


@app.route("/api/save-search", methods=["POST"])
def save_search():
    payload = request.get_json(silent=True)
    flight, error = validate_flight_payload(payload)
    if error:
        return jsonify(error=error), 400
    if not isinstance(payload.get("probability"), (int, float)) or isinstance(
        payload["probability"], bool
    ):
        return jsonify(error="Probability must be a number from 0 to 100."), 400
    probability = float(payload["probability"])
    if not math.isfinite(probability) or not 0 <= probability <= 100:
        return jsonify(error="Probability must be a number from 0 to 100."), 400
    risk = payload.get("risk")
    if not isinstance(risk, str) or risk not in {"Low", "Medium", "High"}:
        return jsonify(error="Risk must be Low, Medium or High."), 400

    user = current_user()
    if not user:
        return jsonify(error="Log in to save searches."), 401
    with db() as conn:
        conn.execute(
            """INSERT INTO searched_flights
               (user_id, origin, destination, airline, flight_date, flight_time,
                probability, risk, searched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                   user["id"], flight["origin"], flight["destination"], flight["airline"],
                   flight["date"], flight["time"], probability, risk,
                   datetime.now(timezone.utc).isoformat(),
            ),
        )
    return jsonify(ok=True)


@app.route("/api/compare-times", methods=["POST"])
def compare_times():
    flight, error = validate_flight_payload(
        request.get_json(silent=True), include_time=False
    )
    if error:
        return jsonify(error=error), 400
    items = []
    for hour in (6, 9, 12, 15, 18, 21):
        time_text = f"{hour:02d}:00"
        row = build_prediction_row({**flight, "time": time_text})
        try:
            probability = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
        except Exception:
            app.logger.exception("Schedule-only time comparison failed.")
            return jsonify(error="Could not compare departure times."), 500
        items.append({
            "time": time_text,
            "probability": round(probability * 100, 1),
            "risk": risk_label(probability),
        })
    best = min(items, key=lambda item: item["probability"])
    return jsonify(items=items, best=best)


@app.route("/batch", methods=["POST"])
def batch():
    """Predict delays for a CSV of normalized BTS schedule rows."""
    if "file" not in request.files:
        return jsonify(error="Please upload a CSV file."), 400
    try:
        df = pd.read_csv(
            request.files["file"],
            dtype={
                "carrier_code": "string",
                "origin_airport": "string",
                "destination_airport": "string",
                "scheduled_departure_dt": "string",
            },
        )
        required = {
            "carrier_code",
            "origin_airport",
            "destination_airport",
            "scheduled_departure_dt",
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing))
        if df.empty:
            raise ValueError("The CSV does not contain any flight rows.")
        if df[list(required)].isna().any().any():
            raise ValueError("Required flight fields cannot be blank.")

        df["carrier_code"] = df["carrier_code"].str.strip().str.upper()
        df["origin_airport"] = df["origin_airport"].map(normalize_airport_code)
        df["destination_airport"] = df["destination_airport"].map(normalize_airport_code)
        allowed_airlines = set(report["options"].get("Airline", []))
        invalid_airlines = sorted(set(df["carrier_code"]) - allowed_airlines)
        if invalid_airlines:
            raise ValueError("Unsupported airline codes: " + ", ".join(invalid_airlines))
        unsupported_airports = sorted(
            (set(df["origin_airport"]) | set(df["destination_airport"]))
            - set(AIRPORT_COORDINATES)
        )
        if unsupported_airports:
            raise ValueError(
                "Missing OurAirports coordinates for: " + ", ".join(unsupported_airports)
            )

        X = transform_dataset_rows(df)
        probability = model.predict_proba(X)[:, 1]
        df["Delay_Probability_pct"] = (probability * 100).round(1)
        df["Predicted_Delay"] = (
            probability >= report["decision_threshold"]
        ).astype(int)
        df["Risk_Level"] = [risk_label(value) for value in probability]
    except (ValueError, KeyError, TypeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        return jsonify(error=f"Could not use this CSV. {exc}"), 400
    except Exception:
        app.logger.exception("Batch schedule-only prediction failed.")
        return jsonify(error="Batch prediction failed. Check the model files."), 500
    buf = io.BytesIO(df.to_csv(index=False).encode())
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name="predictions.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
