"""Import recent BTS on-time records for SkyCast's historical summaries."""
import argparse
import calendar
import io
import os
import tempfile
import zipfile
from datetime import datetime
from html.parser import HTMLParser

import pandas as pd
import requests

from airports import normalize_airport_code


EXPORT_URL = (
    "https://www.transtats.bts.gov/"
    "DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr="
)
EXPORT_FIELDS = (
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "DEP_DELAY",
    "CANCELLED",
)
OUTPUT_COLUMNS = (
    "carrier_code",
    "origin_airport",
    "destination_airport",
    "departure_delay",
    "cancelled_code",
    "scheduled_departure_dt",
)


class HiddenFieldParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "input":
            return
        values = dict(attrs)
        if values.get("type", "").lower() == "hidden" and values.get("name", "").startswith("__"):
            self.fields[values["name"]] = values.get("value", "")


def normalize_bts_rows(raw):
    missing = sorted(set(EXPORT_FIELDS) - set(raw.columns))
    if missing:
        raise ValueError("BTS export is missing fields: " + ", ".join(missing))

    flight_date = pd.to_datetime(
        raw["FL_DATE"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce",
    )
    departure_time = pd.to_numeric(raw["CRS_DEP_TIME"], errors="coerce")
    hour = (departure_time // 100).where(departure_time.notna())
    minute = departure_time.mod(100)
    valid_time = hour.between(0, 23) & minute.between(0, 59)
    scheduled = (
        flight_date
        + pd.to_timedelta(hour.where(valid_time), unit="h")
        + pd.to_timedelta(minute.where(valid_time), unit="m")
    )
    cancelled = pd.to_numeric(raw["CANCELLED"], errors="coerce")
    cancelled_code = cancelled.eq(0).map({True: "N", False: "Y"})

    return pd.DataFrame({
        "carrier_code": raw["OP_UNIQUE_CARRIER"].astype("string").str.strip().str.upper(),
        "origin_airport": raw["ORIGIN"].astype("string").map(normalize_airport_code),
        "destination_airport": raw["DEST"].astype("string").map(normalize_airport_code),
        "departure_delay": pd.to_numeric(raw["DEP_DELAY"], errors="coerce"),
        "cancelled_code": cancelled_code,
        "scheduled_departure_dt": scheduled,
    }, columns=OUTPUT_COLUMNS)


def export_month(session, year, month):
    page = session.get(EXPORT_URL, timeout=30)
    page.raise_for_status()
    hidden = HiddenFieldParser()
    hidden.feed(page.text)
    if not hidden.fields:
        raise RuntimeError("BTS export form state could not be read.")

    payload = dict(hidden.fields)
    payload.update({
        "cboGeography": "All",
        "cboYear": str(year),
        "cboPeriod": str(month),
        "btnDownload": "Download",
    })
    payload.update({field: "on" for field in EXPORT_FIELDS})
    response = session.post(EXPORT_URL, data=payload, timeout=120)
    response.raise_for_status()
    if not zipfile.is_zipfile(io.BytesIO(response.content)):
        raise RuntimeError(f"BTS did not return a ZIP export for {year}-{month:02d}.")

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise RuntimeError(f"Unexpected BTS export contents for {year}-{month:02d}.")
        raw = pd.read_csv(
            io.BytesIO(archive.read(csv_names[0])),
            usecols=list(EXPORT_FIELDS),
            dtype="string",
            low_memory=False,
        )
    normalized = normalize_bts_rows(raw)
    if normalized.empty:
        raise RuntimeError(f"BTS returned no flight rows for {year}-{month:02d}.")
    return normalized


def month_sequence(start, end):
    start_month = datetime.strptime(start, "%Y-%m")
    end_month = datetime.strptime(end, "%Y-%m")
    if start_month > end_month:
        raise ValueError("Start month must not be after end month.")
    current = start_month
    while current <= end_month:
        yield current.year, current.month
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)


def save_month(frame, output_dir, year, month):
    os.makedirs(output_dir, exist_ok=True)
    destination = os.path.join(output_dir, f"{year}-{month:02d}.csv.gz")
    descriptor, temporary = tempfile.mkstemp(dir=output_dir, suffix=".tmp")
    os.close(descriptor)
    try:
        frame.to_csv(temporary, index=False, compression="gzip")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return destination


def main():
    parser = argparse.ArgumentParser(description="Import monthly BTS flight records.")
    parser.add_argument("start", help="First month to import, YYYY-MM")
    parser.add_argument("end", help="Last month to import, YYYY-MM")
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "flight_delay_dataset", "bts_recent"),
    )
    args = parser.parse_args()
    months = list(month_sequence(args.start, args.end))
    session = requests.Session()
    for year, month in months:
        frame = export_month(session, year, month)
        path = save_month(frame, args.output, year, month)
        print(
            f"{year}-{month:02d}: {len(frame):,} records saved "
            f"({calendar.month_name[month]}) to {path}"
        )


if __name__ == "__main__":
    main()
