import sqlite3
import tempfile
import unittest
from pathlib import Path

from ioa.profile_report import summarize_profile


class ProfileReportTests(unittest.TestCase):
    def test_measurement_clips_kernels_and_merges_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.sqlite"
            conn = sqlite3.connect(path)
            try:
                conn.executescript("""
                    CREATE TABLE StringIds(id INTEGER, value TEXT);
                    CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, text TEXT, textId INTEGER);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                        start INTEGER, end INTEGER, deviceId INTEGER, demangledName INTEGER);
                    INSERT INTO StringIds VALUES (1, 'measure'), (2, 'kernel');
                    INSERT INTO NVTX_EVENTS VALUES (100, 200, NULL, 1);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                        (20, 90, 0, 2), (90, 150, 0, 2), (140, 220, 0, 2);
                """)
                conn.commit()
            finally:
                conn.close()
            result = summarize_profile(path, "measure")
            self.assertEqual(result["kernel_count"], 2)
            self.assertAlmostEqual(result["cumulative_kernel_ms"], 110 / 1e6)
            self.assertAlmostEqual(result["devices"]["0"]["kernel_active_ms"], 100 / 1e6)
