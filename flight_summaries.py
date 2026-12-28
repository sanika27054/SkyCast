"""Aggregated historical delay rates from the supplied monthly flight files."""
import glob
import gzip
import json
import logging
import os
import tempfile
import threading

import pandas as pd

from airports import normalize_airport_code


logger = logging.getLogger(__name__)
_CACHE_VERSION = 3
_MIN_ROUTE_FLIGHTS = 100
_COLUMNS = [
    "carrier_code",
    "origin_airport",
    "destination_airport",
    "departure_delay",
    "cancelled_code",
    "scheduled_departure_dt",
]
_GROUPS = {
    "months": ["month"],
    "periods": ["period"],
    "airlines": ["airline"],
    "airports": ["origin"],
    "routes": ["origin", "destination"],
    "hours": ["hour"],
    "weekdays": ["weekday"],
    "airport_hours": ["origin", "hour"],
    "airline_hours": ["airline", "hour"],
    "airport_airline_hours": ["origin", "airline", "hour"],
    "airport_weekdays": ["origin", "weekday"],
    "airline_weekdays": ["airline", "weekday"],
    "airport_airline_weekdays": ["origin", "airline", "weekday"],
    "airport_months": ["origin", "month"],
    "airline_months": ["airline", "month"],
    "airport_airline_months": ["origin", "airline", "month"],
    "route_airline_hours": ["origin", "destination", "airline", "hour"],
}


def _merge_group(target, frame, columns):
    grouped = (
        frame.groupby(columns, observed=True)["delayed"]
        .agg(flights="size", delayed="sum")
        .reset_index()
    )
    for row in grouped.itertuples(index=False, name=None):
        key_values = row[:len(columns)]
        key = key_values[0] if len(key_values) == 1 else tuple(key_values)
        counts = target.setdefault(key, [0, 0])
        counts[0] += int(row[-2])
        counts[1] += int(row[-1])


class FlightSummaries:
    """Lazily scan the monthly CSVs once and retain compact aggregate counts."""

    def __init__(self, data_dir=None, chunk_size=120_000, cache_path=None):
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "flight_delay_dataset")
        self.chunk_size = chunk_size
        self.cache_path = cache_path
        self._data = None
        self._lock = threading.Lock()

    @staticmethod
    def _signature(paths):
        return [
            {
                "name": os.path.basename(path),
                "size": os.path.getsize(path),
            }
            for path in paths
        ]

    def _read_cache(self, signature=None):
        if not self.cache_path or not os.path.isfile(self.cache_path):
            return None
        try:
            with gzip.open(self.cache_path, "rt", encoding="utf-8") as cache_file:
                cached = json.load(cache_file)
            if not isinstance(cached, dict):
                raise ValueError("Cache root must be a JSON object.")
            if cached.get("version") != _CACHE_VERSION:
                return None
            if signature is not None and cached.get("source_signature") != signature:
                return None
            counts = {}
            for name, entries in cached["counts"].items():
                counts[name] = {}
                for key_parts, flights, delayed in entries:
                    key = key_parts[0] if len(key_parts) == 1 else tuple(key_parts)
                    counts[name][key] = [flights, delayed]
            return {"counts": counts, "totals": cached["totals"]}
        except (OSError, EOFError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            logger.warning("Flight summary cache could not be read: %s", error)
            return None

    def _write_cache(self, data, signature):
        if not self.cache_path:
            return
        parent = os.path.dirname(os.path.abspath(self.cache_path))
        os.makedirs(parent, exist_ok=True)
        temporary = None
        try:
            descriptor, temporary = tempfile.mkstemp(dir=parent, suffix=".tmp")
            os.close(descriptor)
            with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as cache_file:
                json.dump({
                    "version": _CACHE_VERSION,
                    "source_signature": signature,
                    "totals": data["totals"],
                    "counts": {
                        name: [
                            [list(key) if isinstance(key, tuple) else [key], value[0], value[1]]
                            for key, value in counter.items()
                        ]
                        for name, counter in data["counts"].items()
                    },
                }, cache_file, separators=(",", ":"))
            os.replace(temporary, self.cache_path)
        except OSError as error:
            logger.warning("Flight summary cache could not be written: %s", error)
            if temporary and os.path.exists(temporary):
                try:
                    os.remove(temporary)
                except OSError as cleanup_error:
                    logger.warning("Temporary flight summary cache could not be removed: %s", cleanup_error)

    def _load(self):
        if self._data is not None:
            return self._data
        with self._lock:
            if self._data is not None:
                return self._data
            paths = sorted(
                glob.glob(os.path.join(self.data_dir, "bts_recent", "*.csv.gz"))
            )
            signature = self._signature(paths) if paths else None
            cached = self._read_cache(signature)
            if cached is not None:
                self._data = cached
                return self._data
            if not paths:
                raise FileNotFoundError(
                    "No recent BTS CSV files or usable summary cache were found in " + self.data_dir
                )

            counts = {name: {} for name in _GROUPS}
            totals = {
                "source_rows": 0,
                "eligible_rows": 0,
                "delayed_rows": 0,
                "coverage_start": None,
                "coverage_end": None,
                "coverage_periods": [],
            }
            coverage_periods = set()
            for path in paths:
                for raw in pd.read_csv(
                    path,
                    usecols=_COLUMNS,
                    chunksize=self.chunk_size,
                    low_memory=False,
                ):
                    totals["source_rows"] += len(raw)
                    departure_delay = pd.to_numeric(raw["departure_delay"], errors="coerce")
                    scheduled = pd.to_datetime(raw["scheduled_departure_dt"], errors="coerce")
                    active = (
                        raw["cancelled_code"].fillna("N").astype(str).str.strip().str.upper().eq("N")
                        & departure_delay.notna()
                        & scheduled.notna()
                    )
                    if not active.any():
                        continue

                    valid_schedule = scheduled.loc[active]
                    chunk_start = valid_schedule.min().strftime("%Y-%m")
                    chunk_end = valid_schedule.max().strftime("%Y-%m")
                    if totals["coverage_start"] is None or chunk_start < totals["coverage_start"]:
                        totals["coverage_start"] = chunk_start
                    if totals["coverage_end"] is None or chunk_end > totals["coverage_end"]:
                        totals["coverage_end"] = chunk_end
                    coverage_periods.update(valid_schedule.dt.strftime("%Y-%m").unique())

                    frame = pd.DataFrame({
                        "airline": raw.loc[active, "carrier_code"].astype("string").str.strip().str.upper(),
                        "origin": raw.loc[active, "origin_airport"].astype("string").map(normalize_airport_code),
                        "destination": raw.loc[active, "destination_airport"].astype("string").map(normalize_airport_code),
                        "hour": scheduled.loc[active].dt.hour.astype("int8"),
                        "weekday": scheduled.loc[active].dt.day_of_week.astype("int8"),
                        "month": scheduled.loc[active].dt.month.astype("int8"),
                        "period": scheduled.loc[active].dt.strftime("%Y-%m"),
                        "delayed": (departure_delay.loc[active] >= 15).astype("int8"),
                    }).dropna()
                    totals["eligible_rows"] += len(frame)
                    totals["delayed_rows"] += int(frame["delayed"].sum())
                    for name, columns in _GROUPS.items():
                        _merge_group(counts[name], frame, columns)

            totals["coverage_periods"] = sorted(coverage_periods)
            self._data = {"counts": counts, "totals": totals}
            self._write_cache(self._data, signature)
            return self._data

    @staticmethod
    def _record(key, value):
        flights, delayed = value
        return {
            "key": key,
            "flights": flights,
            "delayed": delayed,
            "delay_rate": delayed / flights if flights else None,
        }

    def _records(self, counter, keys=None):
        data = self._load()["counts"][counter]
        records = [self._record(key, value) for key, value in data.items()]
        if keys is not None:
            records = [dict(zip(keys, row["key"] if isinstance(row["key"], tuple) else (row["key"],)), **{k: v for k, v in row.items() if k != "key"}) for row in records]
        return records

    def overview(self):
        data = self._load()
        totals = data["totals"]
        months = sorted(self._records("periods", ["period"]), key=lambda item: item["period"])
        airlines = sorted(
            self._records("airlines", ["airline"]),
            key=lambda item: (item["delay_rate"], item["airline"]),
        )
        return {
            "period": self.period(totals),
            "source_rows": totals["source_rows"],
            "flights": totals["eligible_rows"],
            "delayed": totals["delayed_rows"],
            "delay_rate": totals["delayed_rows"] / totals["eligible_rows"] if totals["eligible_rows"] else None,
            "months": months,
            "airlines": airlines,
            "sampled": False,
        }

    @staticmethod
    def period(totals):
        periods = totals.get("coverage_periods", [])
        if periods:
            ranges = []
            start = end = periods[0]
            for period in periods[1:]:
                year, month = map(int, end.split("-"))
                next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
                if period == f"{next_year:04d}-{next_month:02d}":
                    end = period
                    continue
                ranges.append((start, end))
                start = end = period
            ranges.append((start, end))
            return " / ".join(
                f"{start} to {end}" if start != end else start
                for start, end in ranges
            )
        if not totals["coverage_start"] or not totals["coverage_end"]:
            return None
        return f"{totals['coverage_start']} to {totals['coverage_end']}"

    def route_rate(self, origin, destination, airline, hour):
        key = (origin, destination, airline, hour)
        value = self._load()["counts"]["route_airline_hours"].get(key, [0, 0])
        return {
            "origin": origin,
            "destination": destination,
            "airline": airline,
            "hour": hour,
            "period": self.overview()["period"],
            "flights": value[0],
            "delayed": value[1],
            "delay_rate": value[1] / value[0] if value[0] else None,
            "sampled": False,
        }

    def airport(self, code):
        data = self._load()["counts"]
        hourly = []
        for hour in range(24):
            flights, delayed = data["airport_hours"].get((code, hour), [0, 0])
            hourly.append({
                "hour": hour,
                "flights": flights,
                "delayed": delayed,
                "delay_rate": delayed / flights if flights else None,
            })
        routes = []
        for key, value in data["routes"].items():
            origin, destination = key
            if origin == code and value[0] >= _MIN_ROUTE_FLIGHTS:
                routes.append({
                    "destination": destination,
                    "flights": value[0],
                    "delayed": value[1],
                    "delay_rate": value[1] / value[0] if value[0] else None,
                })
        routes.sort(key=lambda item: (-item["delay_rate"], -item["flights"], item["destination"]))
        flights, delayed = data["airports"].get(code, [0, 0])
        return {
            "airport": code,
            "period": self.overview()["period"],
            "flights": flights,
            "delayed": delayed,
            "delay_rate": delayed / flights if flights else None,
            "hourly": hourly,
            "most_delayed_routes": routes[:10],
            "sampled": False,
        }

    def trends(self, airport=None, airline=None):
        counts = self._load()["counts"]
        if airport and airline:
            hour_key, weekday_key, month_key = "airport_airline_hours", "airport_airline_weekdays", "airport_airline_months"
            prefix = (airport, airline)
        elif airport:
            hour_key, weekday_key, month_key = "airport_hours", "airport_weekdays", "airport_months"
            prefix = (airport,)
        elif airline:
            hour_key, weekday_key, month_key = "airline_hours", "airline_weekdays", "airline_months"
            prefix = (airline,)
        else:
            hour_key, weekday_key, month_key = "hours", "weekdays", "months"
            prefix = ()

        def dimension_records(counter_name, column, values):
            rows = []
            for value in values:
                key = (*prefix, value)
                flights, delayed = counts[counter_name].get(key[0] if len(key) == 1 else key, [0, 0])
                rows.append({
                    column: value,
                    "flights": flights,
                    "delayed": delayed,
                    "delay_rate": delayed / flights if flights else None,
                })
            return rows

        return {
            "period": self.overview()["period"],
            "airport": airport,
            "airline": airline,
            "hours": dimension_records(hour_key, "hour", range(24)),
            "weekdays": dimension_records(weekday_key, "weekday", range(7)),
            "months": dimension_records(month_key, "month", range(1, 13)),
            "sampled": False,
        }

    def airline_codes(self):
        return sorted(self._load()["counts"]["airlines"])

    def airport_codes(self):
        return sorted(self._load()["counts"]["airports"])


if __name__ == "__main__":
    cache_path = os.path.join(os.path.dirname(__file__), "model", "flight_summaries.json.gz")
    summary = FlightSummaries(cache_path=cache_path)
    overview = summary.overview()
    print(f"BTS summary cache built for {overview['period']}:")
    print(f"{overview['flights']:,} eligible flights from {overview['source_rows']:,} source rows.")
