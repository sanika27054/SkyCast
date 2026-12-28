"""Live weather and traffic snapshots for supported U.S. airports.

Weather: Open-Meteo (free, no API key).
Live traffic and recent departures: OpenSky Network (free, no API key).
Responses are cached so the site stays fast and stays inside the free rate limits.
If a live source fails, the last good cached value is used when possible.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from airports import AIRPORTS

ICAO_TO_IATA = {v[0]: k for k, v in AIRPORTS.items()}

_cache = {}
_lock = threading.Lock()


def _fetch_safe(key, ttl, fn):
    """Return (value, error). error is None, 'cached' or 'unavailable'."""
    now = time.time()
    with _lock:
        hit = _cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1], None
    try:
        value = fn()
        with _lock:
            _cache[key] = (time.time(), value)
        return value, None
    except Exception:
        if hit:
            return hit[1], "cached"
        return None, "unavailable"


def _condition_from_wmo(code, visibility_km):
    if code >= 95:
        return "Thunderstorm"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82):
        return "Rain"
    if code in (45, 48) or visibility_km < 2:
        return "Fog"
    if visibility_km < 4:
        return "Haze"
    if code in (2, 3):
        return "Cloudy"
    return "Clear/Partly Cloudy"


def fetch_weather(code):
    _, _, lat, lon, _ = AIRPORTS[code]
    zone = ZoneInfo(AIRPORTS[code][4])
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,cloud_cover,visibility,wind_speed_10m,weather_code",
            "wind_speed_unit": "kmh",
            "timezone": zone.key,
            "forecast_days": 1,
        },
        timeout=8,
    )
    r.raise_for_status()
    cur = r.json()["current"]
    vis_km = round((cur.get("visibility") or 10000) / 1000, 1)
    condition = _condition_from_wmo(cur.get("weather_code") or 0, vis_km)
    return {
        "temperature_c": round(cur["temperature_2m"], 1),
        "humidity_pct": int(round(cur["relative_humidity_2m"])),
        "wind_speed_kmh": round(cur["wind_speed_10m"], 1),
        "visibility_km": vis_km,
        "rainfall_mm": round(cur.get("precipitation") or 0.0, 1),
        "cloud_cover_pct": int(round(cur.get("cloud_cover") or 0)),
        "condition": condition,
        "observed_at": cur.get("time"),
        "source": "Open-Meteo",
    }


def fetch_live_flights(code):
    _, _, lat, lon, _ = AIRPORTS[code]
    d = 0.45
    r = requests.get(
        "https://opensky-network.org/api/states/all",
        params={
            "lamin": round(lat - d, 3),
            "lomin": round(lon - d, 3),
            "lamax": round(lat + d, 3),
            "lomax": round(lon + d, 3),
        },
        timeout=10,
    )
    r.raise_for_status()
    states = (r.json() or {}).get("states") or []
    planes = []
    airborne = 0
    for s in states:
        on_ground = bool(s[8])
        if not on_ground:
            airborne += 1
        alt = s[7] if s[7] is not None else s[13]
        planes.append({
            "callsign": (s[1] or "").strip() or s[0],
            "country": s[2],
            "altitude_m": round(alt) if alt is not None else None,
            "speed_kmh": round((s[9] or 0) * 3.6),
            "on_ground": on_ground,
        })
    planes.sort(key=lambda p: (p["on_ground"], p["callsign"]))
    return {
        "aircraft_count": len(planes),
        "airborne_count": airborne,
        "flights": planes[:8],
        "updated_at": int(time.time()),
        "source": "OpenSky Network",
    }


def fetch_departures(code):
    icao = AIRPORTS[code][0]
    zone = ZoneInfo(AIRPORTS[code][4])
    now = int(time.time())
    r = requests.get(
        "https://opensky-network.org/api/flights/departure",
        params={"airport": icao, "begin": now - 7200, "end": now},
        timeout=10,
    )
    r.raise_for_status()
    rows = r.json() or []
    rows.sort(key=lambda x: x.get("lastSeen") or 0, reverse=True)
    items = []
    for f in rows[:8]:
        callsign = (f.get("callsign") or "").strip() or f.get("icao24", "?")
        dest = f.get("estArrivalAirport")
        items.append({
            "callsign": callsign,
            "destination": ICAO_TO_IATA.get(dest, dest or "—"),
            "time": datetime.fromtimestamp(f.get("lastSeen") or 0, zone).strftime("%H:%M"),
        })
    return {"items": items, "updated_at": int(time.time()), "source": "OpenSky Network"}


def estimate_congestion(weather, flights, hour):
    """Congestion index from 1 (calm) to 10 (very busy).

    Uses live airborne traffic near the airport, the time of day (peak hours)
    and the current weather at the airport.
    """
    airborne = flights.get("airborne_count", 0) if flights else 0
    total = flights.get("aircraft_count", 0) if flights else 0
    peak = 7 <= hour <= 10 or 17 <= hour <= 21
    score = 2.0 + min(3.5, airborne * 0.15) + min(1.0, total * 0.05)
    if peak:
        score += 1.3
    condition = weather.get("condition", "") if weather else ""
    if condition == "Rain":
        score += 1.0
    elif condition == "Thunderstorm":
        score += 1.5
    elif condition in ("Fog", "Haze"):
        score += 1.2
    elif condition == "Snow":
        score += 1.4
    return round(max(1.0, min(10.0, score)), 1)


def get_live(code):
    """Live snapshot for one airport: weather, traffic, departures, congestion."""
    _, city, _, _, _ = AIRPORTS[code]
    zone = ZoneInfo(AIRPORTS[code][4])
    now = datetime.now(zone)

    with ThreadPoolExecutor(max_workers=3) as pool:
        fw = pool.submit(_fetch_safe, ("weather", code), 600, lambda: fetch_weather(code))
        ff = pool.submit(_fetch_safe, ("flights", code), 90, lambda: fetch_live_flights(code))
        fd = pool.submit(_fetch_safe, ("departures", code), 300, lambda: fetch_departures(code))
        weather, w_err = fw.result()
        flights, f_err = ff.result()
        departures, d_err = fd.result()

    notes = []
    for name, err in (("Weather", w_err), ("Live traffic", f_err), ("Departures", d_err)):
        if err == "cached":
            notes.append(f"{name} is showing cached data.")
        elif err == "unavailable":
            notes.append(f"{name} is not available right now.")

    congestion = estimate_congestion(weather, flights, now.hour)
    level = "Low" if congestion < 4 else "Medium" if congestion < 7 else "High"

    return {
        "airport": code,
        "icao": AIRPORTS[code][0],
        "city": city,
        "local_time": now.strftime("%H:%M:%S"),
        "local_date": now.strftime("%a, %d %b %Y"),
        "timezone": now.tzname(),
        "timezone_id": zone.key,
        "weather": weather,
        "flights": flights,
        "departures": departures,
        "congestion": congestion,
        "congestion_level": level,
        "note": " ".join(notes),
        "sources": {"weather": "Open-Meteo", "traffic": "OpenSky Network"},
        "server_time": int(time.time()),
    }
