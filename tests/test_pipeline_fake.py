"""CPU tests of surface geometry and painting with a synthetic dense page-finder output and a fake reader."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from p3d_entry import pipeline as P  # noqa: E402
from p3d_entry import surfaces as S  # noqa: E402


def cfg():
    return dict(cube=64, dense_stride=2, dense_half=0.5, orientation="u,-v",
                surfaces=dict(variant="base", thr=0.5, max_jump=2.0, min_frac=0.15, min_cols=100),
                slab=dict(step_voxels=9.6 / 9.362, n_planes=21, smooth_sigma=2.0, cut=3.5, min_px=16),
                reader=dict(name="fake"))


def synthetic_dense(n=64, centre_yx=(-1000.0, 1000.0)):
    """One plane through the crop centre, perpendicular to the direction toward the centre."""
    d = 2
    g = n // d
    idx = (np.arange(g) * d + 0.5).astype(np.float32)
    Z, Y, X = np.meshgrid(idx, idx, idx, indexing="ij")
    fr = S.frame(np.zeros(3), cube=n, centre_yx=centre_yx)
    s = (Z - fr["centre"][0]) * fr["r"][0] + (Y - fr["centre"][1]) * fr["r"][1] + (X - fr["centre"][2]) * fr["r"][2]
    p = 0.99 * np.exp(-0.5 * (s / 2.0) ** 2) + 1e-4
    sheet = np.log(p / (1 - p)).astype(np.float32)
    return dict(sheet=sheet, face=np.zeros_like(sheet), stride=d)


class FakeReader:
    def predict(self, slab21):
        assert slab21.shape[0] == 21
        return np.full(slab21.shape[1:], 0.75, np.float32)


class SyntheticTest(unittest.TestCase):
    def test_one_surface_extracted(self):
        dense = synthetic_dense()
        sfs, fr, info = P.stage_a(dense, 64, (-1000.0, 1000.0), cfg(), log=lambda *a: None)
        self.assertGreaterEqual(len(sfs), 1)
        big = max(sfs, key=lambda s: s["n_columns"])
        self.assertGreater(big["n_columns"], 100)

    def test_crop_infer_writes_ink(self):
        dense = synthetic_dense()
        crop = np.full((64, 64, 64), 80, np.uint8)
        res = P.infer_crop(crop, (-1000.0, 1000.0), cfg(), dense=dense, reader=FakeReader(), log=lambda *a: None)
        ink = res["ink"]
        self.assertEqual(ink.shape, (64, 64, 64))
        self.assertEqual(str(ink.dtype), "float16")
        self.assertGreater(int(np.isfinite(ink).sum()), 100)
        vals = ink[np.isfinite(ink)]
        self.assertTrue(np.allclose(vals.astype(np.float32), 0.75))

    def test_empty_crop_gives_all_nan(self):
        dense = dict(sheet=np.full((32, 32, 32), -20.0, np.float32), face=np.zeros((32, 32, 32), np.float32), stride=2)
        crop = np.zeros((64, 64, 64), np.uint8)
        res = P.infer_crop(crop, (-1000.0, 1000.0), cfg(), dense=dense, reader=FakeReader(), log=lambda *a: None)
        self.assertEqual(int(np.isfinite(res["ink"]).sum()), 0)

    def test_thick_paint_closest_sheet_wins(self):
        """Two flat sheets 4 voxels apart: 3 voxels to each side are painted, and between them the nearer sheet counts."""
        y, x = np.meshgrid(np.arange(16.0), np.arange(16.0), indexing="ij")
        def sheet(z, v):
            return dict(pos=np.stack([np.full_like(y, z), y, x], -1), nrm=np.broadcast_to([1.0, 0.0, 0.0], y.shape + (3,)),
                        valid=np.ones(y.shape, bool), prob=np.full(y.shape, v, np.float32))
        items = [sheet(5.0, 0.2), sheet(9.0, 0.9)]
        for order in (items, items[::-1]):
            ink = np.asarray(P.stage_c(order, 16, 3)[0], np.float32)
            np.testing.assert_allclose(ink[2:7], 0.2, atol=1e-3)
            np.testing.assert_allclose(ink[7:13], 0.9, atol=1e-3)  # layer 7 is equally far from both: the higher value
            self.assertTrue(np.isnan(ink[:2]).all() and np.isnan(ink[13:]).all())

    def test_no_gaps_although_pixels_are_wider_than_voxels(self):
        """Pixels 1.025 voxels apart step over one voxel row in 40: it is filled, also with a box around part of the crop."""
        k = (np.arange(63) - 31) * 9.6 / 9.362 + 32.0
        y, x = np.meshgrid(k, k, indexing="ij")
        item = dict(pos=np.stack([y, np.full_like(y, 32.0), x], -1), nrm=np.broadcast_to([0.0, 1.0, 0.0], y.shape + (3,)),
                    valid=np.ones(y.shape, bool), prob=(y / 64).astype(np.float32))
        ink = np.asarray(P.stage_c([item], 64, 3)[0], np.float32)
        part = ink[2:62, 29:36, 2:62]
        self.assertGreater(float(np.isfinite(part).mean()), 0.998)  # only where two such rows cross a voxel stays empty
        self.assertLess(float(np.nanmax(np.abs(part - np.arange(2, 62)[:, None, None] / 64))), 0.02)
        for box in (([0, 0, 0], [13, 64, 64]), ([12, 30, 5], [52, 33, 53])):
            s = tuple(slice(a, b) for a, b in zip(*box))
            cut = np.asarray(P.stage_c([item], 64, 3, need_box=box)[0], np.float32)
            np.testing.assert_array_equal(cut[s], ink[s])
            self.assertEqual(int(np.isfinite(cut).sum()), int(np.isfinite(ink[s]).sum()))

    def test_painting_setting_is_checked(self):
        self.assertEqual(P.painting_half_width(dict(painting=dict(half_width=3))), 3.0)
        self.assertEqual(P.painting_half_width({}), 1.0)
        for bad in (None, 3, dict(half_widht=3), dict(half_width="3"), dict(half_width=None), dict(half_width=0), dict(half_width=7), dict(half_width=True)):
            with self.assertRaises(ValueError):
                P.painting_half_width(dict(painting=bad))


if __name__ == "__main__":
    unittest.main()
