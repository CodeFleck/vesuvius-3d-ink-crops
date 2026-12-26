"""volume.crop_margin: crops fade into each other across blocks; the output does not depend on the order of the work. No weights, no scan data."""
import copy
import os
import shutil
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from p3d_entry.borders import NONE, SCALE, Borders, pack  # noqa: E402
from p3d_entry.config import load_config  # noqa: E402
from p3d_entry.volume import ArraySource, Umbilicus, ZarrWriter, axis_origins, run_volume  # noqa: E402

TMP = os.path.join(HERE, "_tmp", "borders")


def toy(margin=0, **vol):
    v = dict(crop_edge=192, stride=128, output_chunk=[128] * 3, blend_floor_voxels=0.5, skip_crop_nonzero_fraction_below=0.001,
             skip_crop_std_below=0.5, max_failed_crops_before_stop=99, **vol)
    if margin is not None:
        v["crop_margin"] = margin
    return dict(voxel_size_um=9.362, painting=dict(half_width=3), surfaces=dict(variant="axis"), volume=v)


def umbilicus():
    u = Umbilicus.__new__(Umbilicus)
    u.z, u.y, u.x, u.meta, u._lines = np.array([0.0, 900.0]), np.full(2, 3000.0), np.full(2, 5000.0), None, {}
    return u


class Src:
    """A scan whose crops only carry their own place."""
    shape, remote, root = (450, 330, 460), False, "toy-9.362um"

    def __init__(self):
        self.n = 0

    def read_crop(self, origin, edge):
        self.n += 1
        c = np.zeros((edge,) * 3, np.uint8)
        c[::2] = 200
        c[0, 0, :3] = [v // 2 for v in origin]
        return c


class Predictor:
    """Ink from the crop's place alone. stop_after: fail there."""

    def __init__(self, fn, stop_after=None):
        self.fn, self.stop_after, self.n = fn, stop_after, 0

    def __call__(self, crop, centre):
        if self.stop_after is not None and self.n >= self.stop_after:
            raise MemoryError("stop here")
        self.n += 1
        return self.fn(tuple(int(v) * 2 for v in crop[0, 0, :3]))


def noise(o):
    r = np.random.default_rng(o)
    v = r.random((192,) * 3).astype(np.float16)
    v[r.random(v.shape) < 0.3] = np.nan
    return v


def level(o):
    """One value a crop, very different between neighbours: only the blending can make it smooth."""
    return np.full((192,) * 3, 0.9 if sum(v // 128 for v in o) % 2 else 0.1, np.float32)


def volume(name, fn, cfg=None, z=(0, 450), stop_after=None, keep=False, shape=Src.shape):
    out = os.path.join(TMP, name)
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    run_volume(Src(), umbilicus(), cfg or toy(), z[0], z[1], out, crop_predictor=Predictor(fn, stop_after), log=lambda *_: None)
    return ZarrWriterReader(out, (z[1] - z[0],) + shape[1:]).all()


class ZarrWriterReader:
    def __init__(self, out, shape):
        self.src, self.shape = ArraySource(out), shape

    def all(self):
        e = max(self.shape)
        return self.src.read_crop((0, 0, 0), e)[tuple(slice(0, n) for n in self.shape)]


class BordersTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def test_no_step_at_any_border(self):
        step = lambda a: max(int(np.abs(np.diff(a.astype(int), axis=d)).max()) for d in range(3))
        self.assertGreater(step(volume("hard", level, toy(None))), 150)  # the old rule, for comparison
        for m in (0, 16):
            self.assertLess(step(volume(f"soft{m}", level, toy(m))), 30 if m else 20)  # a margin leaves a shorter fade

    def test_weight(self):
        bo = Borders(TMP, (700, 300, 192), [axis_origins(n, 192, 128) for n in (700, 300, 192)], 192, 16, ((0, 0, 0), (700, 300, 192)), {}.get, bool)
        w = bo.weight((128, 0, 0), *bo.crop_region((128, 0, 0)))
        self.assertEqual(w.shape, (160, 176, 192))  # used up to the scan's edge in y and x
        np.testing.assert_array_equal(w[:3, 0, 0], [0.5, 1.5, 2.5])
        self.assertEqual((w[80, 0, 0], w[80, 175, 5]), (79.5, 0.5))

    def test_split_and_restart_change_nothing(self):
        whole = volume("whole", noise)
        self.assertGreater((whole > 0).mean(), 0.6)
        self.assertFalse(os.path.exists(os.path.join(TMP, "whole", ".p3d_borders")))
        for cuts in ((0, 256, 450), (0, 100, 272, 450)):
            parts = [volume(f"part{a}", noise, z=(a, b)) for a, b in zip(cuts, cuts[1:])]
            np.testing.assert_array_equal(np.concatenate(parts), whole)
        for n in (5, 14):
            with self.assertRaises(MemoryError):
                volume("again", noise, stop_after=n, keep=n > 5)
        np.testing.assert_array_equal(volume("again", noise, keep=True), whole)
        with self.assertRaises(MemoryError):
            volume("lost", noise, stop_after=14)
        shutil.rmtree(os.path.join(TMP, "lost", ".p3d_borders"))
        with self.assertRaisesRegex(ValueError, "is gone"):
            volume("lost", noise, keep=True)

    def test_order_of_blocks_and_a_block_run_again(self):
        shape, edge, margin = (700, 300, 192), 192, 0
        origins = [axis_origins(n, edge, 128) for n in shape]
        box = ((10, 0, 0), (660, 300, 192))
        ink = {(z, y, x): pack(noise((z, y, x))) for z in origins[0] for y in origins[1] for x in origins[2]}
        num, den = np.zeros(shape), np.zeros(shape)
        first = None
        for seed in (None, 1, 2):
            out, done = os.path.join(TMP, f"order{seed}"), {}
            shutil.rmtree(out, ignore_errors=True)
            wr = ZarrWriter(out, [b - a for a, b in zip(*box)], offset_zyx=box[0])
            bo = Borders(out, shape, origins, edge, margin, box, done.get, lambda r: r is not None)

            def run(key):
                crops = []
                for o in ((z, y, x) for z in bo.axes[0][bo.at[key][0]][0] for y in bo.axes[1][bo.at[key][1]][0] for x in bo.axes[2][bo.at[key][2]][0]):
                    lo, hi = bo.crop_region(o)
                    crops.append((o, ink[o][tuple(slice(a - c, b - c) for a, b, c in zip(lo, hi, o))]))
                    if seed is None and key not in done:
                        t, q = tuple(slice(a, b) for a, b in zip(lo, hi)), tuple(slice(a - c, b - c) for a, b, c in zip(lo, hi, o))
                        f = np.where(ink[o][q] != NONE, bo.weight(o, lo, hi), 0).astype(float)
                        num[t] += ink[o][q] / SCALE * f
                        den[t] += f
                bo.finish(key, crops, wr, os.replace)
                done[key] = 1
                bo.tidy(key)
            keys = list(bo.at)
            if seed is not None:
                keys = [keys[i] for i in np.random.default_rng(seed).permutation(len(keys))]
            for k in keys:
                run(k)
            got = wr.read_region(box[0], [b - a for a, b in zip(*box)])
            if first is None:
                first = got
                want = np.where(den > 0, num / np.maximum(den, 0.5), 0)[10:660] * 255
                self.assertLess(np.abs(got - want).max(), 0.501)
                del done[keys[2]]  # run again after its neighbours' files are gone: what is final stays
                run(keys[2])
                got = wr.read_region(box[0], first.shape)
            np.testing.assert_array_equal(got, first)
            self.assertFalse(os.listdir(bo.dir))

    def test_setting(self):
        cfg = load_config(os.path.join(os.path.dirname(HERE), "config.json"))
        self.assertEqual(cfg["volume"]["crop_margin"], 0)
        for bad in (32, -1, True, 1.5, "16"):
            with self.assertRaises(ValueError):
                volume("bad", level, copy.deepcopy(toy(bad)))


if __name__ == "__main__":
    unittest.main()
