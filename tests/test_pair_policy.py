import unittest
from core.pair_policy import pair_threshold

class PairPolicyTests(unittest.TestCase):
    def test_difficult_pairs_are_stricter(self):
        self.assertGreater(pair_threshold(0, 10, 10), pair_threshold(100, 500, 500))
    def test_clamping(self):
        self.assertEqual(pair_threshold(0, 0, 0, base=0.9, strength=1), 1.0)
    def test_invalid_scale(self):
        with self.assertRaises(ValueError):
            pair_threshold(0, 0, 0, overlap_scale=0)

if __name__ == "__main__":
    unittest.main()
