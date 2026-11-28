import unittest

from layerrelay.budget import parse_budget


class BudgetTests(unittest.TestCase):
    def test_units_and_legacy_bytes(self):
        for text, expected in (("Auto", "auto"), ("512 MB", 512_000_000),
                               ("1gb", 10**9), ("1GiB", 2**30),
                               ("6MiB", 6 * 2**20), (128, 128)):
            with self.subTest(value=text):
                self.assertEqual(parse_budget(text), expected)

    def test_invalid_limits(self):
        for value in (0, -1, True, "0GB", "512", "automatic"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_budget(value)
