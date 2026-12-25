import unittest

from ioa.performance_comparison import describe, median_interval


class PerformanceComparisonTests(unittest.TestCase):
    def test_small_samples_do_not_report_a_95_percent_interval(self):
        self.assertIsNone(median_interval([1, 2, 3, 4, 5], 0.95))
        self.assertEqual(median_interval([6, 2, 5, 1, 4, 3], 0.95),
                         {"lower": 1, "upper": 6, "coverage": 0.96875})

    def test_round_statistics_preserve_the_samples(self):
        self.assertEqual(describe([10, 110, 11]),
                         {"values": [10, 110, 11], "median": 11, "min": 10, "max": 110, "mad": 1})
