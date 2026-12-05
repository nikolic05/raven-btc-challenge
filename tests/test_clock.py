
import unittest
import numpy as np

from research.clock import repair_receive_times
from research.gaps import detect_gaps, gap_mask

S = 1_000_000


class TestClockCorrection(unittest.TestCase):

    def test_monotonic_correction(self):

        raw = np.array([
            100_000, 120_000, 115_000,
            118_000, 125_000,
        ])

        original = raw.copy()
        corrected = repair_receive_times(raw)

        np.testing.assert_array_equal(
            corrected,
            [100_000, 120_000, 120_000,
             120_000, 125_000],
        )

        np.testing.assert_array_equal(raw, original)

        self.assertTrue(np.all(corrected >= raw))


    def test_correction_across_batches(self):

        corrected = repair_receive_times(
            [980_000, 990_000, 1_020_000],
            previous_ts=1_000_000,
        )

        np.testing.assert_array_equal(
            corrected,
            [1_000_000, 1_000_000, 1_020_000],
        )


    def test_large_regression_rejected(self):

        with self.assertRaises(ValueError):
            repair_receive_times(
                [200_001, 100_000]
            )



    def test_bounded_clock_regressions(self):

        for correction in (50_469, 100_000):

            with self.subTest(correction=correction):

                raw = np.array([
                    200_000,
                    200_000 - correction,
                    210_000,
                ])

                corrected = repair_receive_times(raw)

                np.testing.assert_array_equal(
                    corrected,
                    [200_000, 200_000, 210_000],
                )

    def test_clock_regression_masks_seconds(self):

        batches = [
            np.array([S + 10_000]),
            np.array([S - 10_000, S + 20_000]),
        ]

        gaps = detect_gaps(
            batches, 0, 3 * S, 5 * S
        )

        self.assertEqual(
            gaps,
            [(S - 10_000, S + 10_000)],
        )

        grid = np.arange(3) * S
        mask = gap_mask(grid, gaps)

        np.testing.assert_array_equal(
            mask,
            [False, True, True],
        )


if __name__ == "__main__":
    unittest.main()

