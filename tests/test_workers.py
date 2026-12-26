"""Helper processes (volume --workers) must not change the output. Toy scan, synthetic page-finder, no weights, no scan data."""
import hashlib
import multiprocessing
import os
import shutil
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from p3d_entry.reader import StudioReader  # noqa: E402
from p3d_entry.volume import ArraySource, Umbilicus, ZarrWriter, run_volume  # noqa: E402

TMP = os.path.join(HERE, "_tmp", "workers")
CFG = dict(cube=64, voxel_size_um=9.362, dense_stride=2, orientation="u,-v",
           surfaces=dict(variant="axis", thr=0.5, max_jump=2.0, min_frac=0.15, min_cols=100),
           slab=dict(n_planes=21, smooth_sigma=2.0, cut=3.5, min_px=16), painting=dict(half_width=3),
           volume=dict(crop_edge=64, stride=40, output_chunk=[32, 32, 32], blend_floor_voxels=0.5,
                       skip_crop_nonzero_fraction_below=0.001, skip_crop_std_below=0.5, max_failed_crops_before_stop=99))


class SheetFinder:
    """Bright voxels are sheet."""

    def predict(self, raw):
        m = raw.reshape(32, 2, 32, 2, 32, 2).mean((1, 3, 5)).astype(np.float32)
        return dict(sheet=(m - 120) / 10, face=np.zeros_like(m), ink=np.zeros_like(m))


class ToyReader:
    """Tiles of 16, in batches of 4; the answer depends on the batch size, as it may on a GPU."""
    takes_need = True

    def __init__(self):
        self.tiles = 0

    def predict(self, slab21, need=None):
        h, w = slab21.shape[1:]
        out = np.zeros((h, w), np.float32)
        pos = [(y, x) for y in range(0, h, 16) for x in range(0, w, 16)]
        for i in range(0, len(pos), 4):
            chunk = pos[i:i + 4]
            if need is not None and not any(need[y:y + 16, x:x + 16].any() for y, x in chunk):
                continue
            self.tiles += len(chunk)
            for y, x in chunk:
                out[y:y + 16, x:x + 16] = slab21[:, y:y + 16, x:x + 16].mean(0) / 400.0 + 0.05 * len(chunk)
        return out


def toy_scan():
    z, y, x = np.meshgrid(*(np.arange(n) for n in (144, 104, 104)), indexing="ij")
    wave = 100 + 70 * np.cos(2 * np.pi * (x + 0.15 * y + 3 * np.sin(z / 25.0)) / 26.0)
    vol = np.clip(wave + np.random.default_rng(0).normal(0, 4, wave.shape), 1, 255).astype(np.uint8)
    vol[:, :, 96:] = 0
    return vol


def files_of(out):
    found = {}
    for folder, _, names in os.walk(os.path.join(out, "0")):
        for name in names:
            with open(os.path.join(folder, name), "rb") as f:
                found[os.path.relpath(f.name, out)] = hashlib.sha256(f.read()).hexdigest()
    return found


class WorkersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(TMP)
        vol = toy_scan()
        ZarrWriter(os.path.join(TMP, "scan-9.362um.zarr"), vol.shape, chunk=(32, 32, 32)).write_region((0, 0, 0), vol)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def run_it(self, name, workers, centre=(52.0, 900.0), reader=None, **kw):
        umb = Umbilicus.__new__(Umbilicus)
        umb.z, umb.y, umb.x, umb.meta, umb._lines = np.array([0.0, 200.0]), np.full(2, centre[0]), np.full(2, centre[1]), None, {}
        out = os.path.join(TMP, name)
        s = run_volume(ArraySource(os.path.join(TMP, "scan-9.362um.zarr")), umb, CFG, 0, 144, out, reader=reader or ToyReader(),
                       pagefinder=SheetFinder(), log=lambda *a: None, workers=workers, **kw)
        return s, files_of(out)

    def test_same_output_and_restart(self):
        s0, a = self.run_it("w0", 0)
        s2, b = self.run_it("w2", 2)
        self.assertEqual(a, b)
        self.assertGreater(len(a), 20)
        self.assertEqual((s0["crops_run"], s0["blocks"]), (s2["crops_run"], s2["blocks"]))

        class Stops(ToyReader):
            def predict(self, *args):
                if self.tiles > 300:
                    raise MemoryError("stop here")
                return super().predict(*args)
        with self.assertRaises(MemoryError):  # a model error ends the run as it does without helpers
            self.run_it("again", 2, reader=Stops())
        s, c = self.run_it("again", 2)
        self.assertGreater(s["blocks_skipped"], 0)
        self.assertEqual(a, c)

    def test_lost_helper_stops_the_run(self):
        class Kills(ToyReader):
            def predict(self, *args):
                if self.tiles > 300:
                    for p in multiprocessing.active_children():
                        p.kill()
                        p.join()
                return super().predict(*args)
        with self.assertRaisesRegex(RuntimeError, "helper process ended"):
            self.run_it("lost", 2, reader=Kills())
        self.assertEqual(self.run_it("lost", 2)[1], self.run_it("lost0", 0)[1])

    def test_need_only_drops_unused_work(self):
        class All(ToyReader):
            takes_need = False
        full, part = All(), ToyReader()
        self.assertEqual(self.run_it("full", 0, reader=full)[1], self.run_it("part", 0, reader=part)[1])
        self.assertLess(part.tiles, full.tiles)

    def test_failed_crop_is_the_same_failure(self):
        # the scroll centre lies exactly on the centre of the crop at (y, x) = (0, 40): no depth axis there
        s0, a = self.run_it("f0", 0, centre=(31.5, 71.5))
        s2, b = self.run_it("f2", 2, centre=(31.5, 71.5))
        self.assertGreater(s0["crops_failed"], 0)
        self.assertEqual(s0["failed_origins"], s2["failed_origins"])
        self.assertEqual(a, b)

    def test_studio_leaves_out_whole_batches_only(self):
        import torch
        rd = StudioReader.__new__(StudioReader)
        rd.p_lo, rd.p_hi, rd.order, rd.batch_size, rd.amp, rd.device = 3, 19, "fwd", 4, "bf16", "cpu"
        sizes = []

        def model(t):
            sizes.append(len(t))
            return t.mean(2) * 4 - 2 + 0.1 * len(t) + torch.zeros(1)
        rd.model = model
        slab = np.random.default_rng(1).integers(1, 200, (21, 300, 260), np.uint8)
        full = rd.predict(slab)
        n = len(sizes)
        need = np.zeros((300, 260), bool)
        need[:40, 100:140] = True
        part = rd.predict(slab, need)
        self.assertTrue(np.array_equal(full[need], part[need]))
        self.assertLess(len(sizes) - n, n)
        rd.only_needed_tiles, rd.model, tiles = True, lambda t: sizes.append(len(t)) or t.mean(2) * 4 - 2, sum(sizes[n:])
        some, m = rd.predict(slab, need), len(sizes)
        self.assertTrue(np.array_equal(rd.predict(slab)[need], some[need]))
        self.assertLess(sum(sizes[:m]) - sum(sizes[:n]) - tiles, tiles)  # fewer tiles than with whole batches


if __name__ == "__main__":
    unittest.main()
