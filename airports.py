"""Current U.S. airports represented in the supplied flight-history dataset."""
import json
import os


_DATA_PATH = os.path.join(os.path.dirname(__file__), "airports_us.json")
with open(_DATA_PATH, encoding="utf-8") as _file:
    _records = json.load(_file)

# code -> (ICAO, city, latitude, longitude, IANA timezone)
AIRPORTS = {
    code: (
        record["icao"],
        record["city"],
        record["lat"],
        record["lon"],
        record["timezone"],
    )
    for code, record in _records.items()
}

# BTS codes absent from the app's live-airport catalog, with coordinates from
# OurAirports. Keep them out of AIRPORTS so they do not imply live-data support.
AIRPORT_COORDINATES = {
    code: (record["lat"], record["lon"])
    for code, record in _records.items()
}
AIRPORT_COORDINATES.update({
    "BIH": (37.373100, -118.363998),
    "CLD": (33.128300, -117.279999),
    "DDC": (37.763401, -99.965599),
    "DEC": (39.834599, -88.865700),
    "FMN": (36.741199, -108.230003),
    "FOD": (42.552624, -94.191237),
    "GUF": (30.290501, -87.671799),
    "HEZ": (31.614817, -91.297331),
    "JST": (40.316101, -78.833900),
    "LAF": (40.412875, -86.939363),
    "LNS": (40.121700, -76.296097),
    "MCW": (43.159801, -93.329716),
    "MGW": (39.643305, -79.917598),
    "MWA": (37.751208, -89.016568),
    "RIW": (43.064201, -108.459999),
    "SHR": (44.769199, -106.980003),
    "VCT": (28.852600, -96.918503),
    "VRB": (27.655600, -80.417901),
})


def normalize_airport_code(code):
    if not isinstance(code, str):
        return code
    normalized = code.strip().upper()
    return "PBI" if normalized == "DJT" else normalized


def label(code):
    """Human-readable airport label, for example 'Atlanta (ATL)'."""
    return f"{AIRPORTS[code][1]} ({code})"
