"""Where the reader's tiles lie. No weights needed: the network is replaced by one that returns a plane of its input."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p3d_entry.reader import StudioReader  # noqa: E402


def reader(trim, step=64, count=None):
    import torch

    def net(t):
        if count is not None:
            count.append(len(t))
        return torch.logit(t[:, :, 5].clamp(0.01, 0.99))
    r = StudioReader.__new__(StudioReader)
    r.batch_size, r.device, r.amp, r.model, r.only_needed_tiles, r.tile_step, r.trim_overhang = 8, "cpu", "none", net, True, step, trim
    return r


class Tiles(unittest.TestCase):
    def test_every_pixel_is_covered_and_nothing_hangs_over(self):
        for size in (34, 64, 95, 96, 97, 160, 191, 192, 261, 330):
            for step in (64, 96):
                s = reader(True, step)._starts(size)
                self.assertEqual(s[0], 0)
                self.assertTrue(all(b - a <= step for a, b in zip(s, s[1:])))
                self.assertGreaterEqual(s[-1] + 96, size)
                self.assertTrue(size < 96 or s[-1] + 96 == size)

    def test_without_trim_the_tiles_are_those_of_older_versions(self):
        for h in (50, 96, 200, 261):
            self.assertEqual(reader(False)._starts(h), sorted(set(list(range(0, h, 64)) + [max(h - 96, 0)])))

    def test_same_picture_with_fewer_tiles(self):
        a = np.random.default_rng(0).integers(1, 200, (16, 230, 170)).astype(np.uint8)
        n0, n1 = [], []
        p0, p1 = reader(False, count=n0).predict16(a), reader(True, count=n1).predict16(a)
        want = np.clip(a[5] / 255.0, 0.01, 0.99)
        self.assertLess(np.abs(p0 - want).max(), 1e-4)
        self.assertLess(np.abs(p1 - want).max(), 1e-4)
        self.assertLess(sum(n1), 0.7 * sum(n0))


if __name__ == "__main__":
    unittest.main()
