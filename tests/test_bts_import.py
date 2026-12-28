import unittest

import pandas as pd

from import_bts_recent import month_sequence, normalize_bts_rows


class RecentBtsImportTests(unittest.TestCase):
    def test_normalizes_scheduled_time_and_cancellation_flag(self):
        raw = pd.DataFrame([
            {
                "FL_DATE": "10/1/2026 12:00:00 AM",
                "OP_UNIQUE_CARRIER": "dl",
                "ORIGIN": "djt",
                "DEST": "lax",
                "CRS_DEP_TIME": "0540",
                "DEP_DELAY": "18.00",
                "CANCELLED": "0.00",
            },
            {
                "FL_DATE": "10/2/2026 12:00:00 AM",
                "OP_UNIQUE_CARRIER": "AA",
                "ORIGIN": "JFK",
                "DEST": "djt",
                "CRS_DEP_TIME": "2400",
                "DEP_DELAY": "",
                "CANCELLED": "1.00",
            },
        ])

        normalized = normalize_bts_rows(raw)

        self.assertEqual(normalized.loc[0, "carrier_code"], "DL")
        self.assertEqual(normalized.loc[0, "origin_airport"], "PBI")
        self.assertEqual(normalized.loc[1, "destination_airport"], "PBI")
        self.assertEqual(normalized.loc[0, "scheduled_departure_dt"], pd.Timestamp("2026-10-01 05:40"))
        self.assertEqual(normalized.loc[0, "cancelled_code"], "N")
        self.assertTrue(pd.isna(normalized.loc[1, "scheduled_departure_dt"]))
        self.assertEqual(normalized.loc[1, "cancelled_code"], "Y")

    def test_month_sequence_crosses_year_boundary(self):
        self.assertEqual(
            list(month_sequence("2025-11", "2026-01")),
            [(2025, 11), (2025, 12), (2026, 1)],
        )


if __name__ == "__main__":
    unittest.main()
