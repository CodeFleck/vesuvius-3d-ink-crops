"""CPU tests with a toy volume and a deterministic crop predictor (no weights, no scan data)."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from p3d_entry.volume import ArraySource, Umbilicus, axis_groups, axis_origins, run_volume  # noqa: E402


class ToySource:
    def __init__(self, arr):
        self.a = np.asarray(arr, np.uint8)
        self.shape = self.a.shape
        self.remote = False
        self.root = "toy"

    def read_crop(self, origin, edge):
        out = np.zeros((edge, edge, edge), np.uint8)
        o = [int(v) for v in origin]
        a = [max(o[d], 0) for d in range(3)]
        b = [min(o[d] + edge, self.shape[d]) for d in range(3)]
        if any(b[d] <= a[d] for d in range(3)):
            return out
        out[a[0] - o[0]:b[0] - o[0], a[1] - o[1]:b[1] - o[1], a[2] - o[2]:b[2] - o[2]] = \
            self.a[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
        return out


def toy_cfg(edge=8, stride=4, chunk=(4, 4, 4)):
    return dict(cube=192, voxel_size_um=9.362,
                volume=dict(crop_edge=edge, stride=stride, output_chunk=list(chunk), blend_floor_voxels=0.5,
                            skip_crop_nonzero_fraction_below=0.0, skip_crop_std_below=0.0),
                surfaces=dict(variant="base"))


def write_umb(z0=0, z1=100):
    p = os.path.join(TMP, f"umb_{z0}_{z1}.json")
    os.makedirs(TMP, exist_ok=True)
    pts = [dict(x=4.0, y=4.0, z=z0), dict(x=4.0, y=4.0, z=z1)]
    json.dump(dict(control_points=pts), open(p, "w"))
    return p


TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp")


class TilingTest(unittest.TestCase):
    def test_origins_cover_axis(self):
        for size, edge, stride in [(6621, 192, 128), (20974, 192, 128), (192, 192, 128), (200, 192, 128),
                                   (500, 192, 128), (384, 192, 128), (300, 192, 100)]:
            o = axis_origins(size, edge, stride)
            self.assertEqual(o[0], 0)
            self.assertEqual(o[-1], max(0, size - edge))
            cov = np.zeros(size, bool)
            for s in o:
                cov[s:s + edge] = True
            self.assertTrue(cov.all(), (size, edge, stride, o))
            for g, a, b in axis_groups(o, size):
                c = np.zeros(size, bool)
                for s in g:
                    c[s:s + edge] = True
                self.assertTrue(c[a:b].all(), (size, edge, stride, o, g, a, b))

    def test_volume_blend_and_resume(self):
        rng = np.random.default_rng(0)
        vol = rng.integers(0, 255, size=(12, 12, 12), dtype=np.uint8)
        cfg = toy_cfg(edge=8, stride=4, chunk=(4, 4, 4))
        umb = write_umb()
        calls = {"n": 0}

        def pred(crop, centre):
            calls["n"] += 1
            return (crop.astype(np.float32) / 255.0).astype(np.float16)

        os.makedirs(TMP, exist_ok=True)
        out = os.path.join(TMP, "out_blend.zarr")
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out, exist_ok=True)
        try:
            src = ToySource(vol)
            u = Umbilicus(umb)
            s1 = run_volume(src, u, cfg, 0, 12, out, log=lambda *a: None, crop_predictor=pred)
            self.assertEqual(s1["blocks"], 1)
            self.assertEqual(s1["crops_run"], 8)
            self.assertTrue(os.path.exists(os.path.join(out, "0", ".zarray")))
            a = ArraySource(out)
            self.assertEqual(tuple(src.shape), (12, 12, 12))
            # resume: no new crop is run
            n0 = calls["n"]
            s2 = run_volume(src, u, cfg, 0, 12, out, log=lambda *a: None, crop_predictor=pred)
            self.assertEqual(calls["n"], n0)
            self.assertEqual(s2["blocks_skipped"], 1)
            self.assertEqual(s2["crops_run"], 0)
            # spot-check a voxel that only crop origin (0,0,0) covers: blend must equal that crop's value
            self.assertEqual(int(a.read_crop((0, 0, 0), 8)[0, 0, 0]), int(vol[0, 0, 0]))
        finally:
            shutil.rmtree(out, ignore_errors=True)
            os.remove(umb)

    def test_prediction_does_not_depend_on_outside_crop(self):
        base = np.full((12, 12, 12), 100, np.uint8)
        altered = base.copy()
        altered[4:, :, :] = 200
        altered[:, 4:, :] = 200
        altered[:, :, 4:] = 200   # differs only outside the crop at origin (0,0,0)
        umb = write_umb()
        cfg = toy_cfg(edge=8, stride=4, chunk=(4, 4, 4))

        def pred(crop, centre):
            return (crop.astype(np.float32) / 255.0).astype(np.float16)

        outs = []
        try:
            for v in (base, altered):
                os.makedirs(TMP, exist_ok=True)
                o = os.path.join(TMP, f"out_indep_{len(outs)}.zarr")
                shutil.rmtree(o, ignore_errors=True)
                os.makedirs(o, exist_ok=True)
                run_volume(ToySource(v), Umbilicus(umb), cfg, 0, 12, o, log=lambda *a: None, crop_predictor=pred)
                outs.append(o)
            a = ArraySource(outs[0]).read_crop((0, 0, 0), 12)
            b = ArraySource(outs[1]).read_crop((0, 0, 0), 12)
            # voxels covered only by crop (0,0,0) are identical; voxels also covered by other crops differ
            np.testing.assert_array_equal(a[:4, :4, :4], b[:4, :4, :4])
            self.assertTrue((a[4:, :, :] != b[4:, :, :]).any())
        finally:
            for o in outs:
                shutil.rmtree(o, ignore_errors=True)
            os.remove(umb)

    def test_read_crop_pads_outside_volume(self):
        vol = np.arange(5 ** 3, dtype=np.uint8).reshape(5, 5, 5)
        src = ToySource(vol)
        c = src.read_crop((-1, -1, -1), 4)
        self.assertEqual(c.shape, (4, 4, 4))
        self.assertEqual(int(c[0, 0, 0]), 0)
        self.assertEqual(int(c[1, 1, 1]), int(vol[0, 0, 0]))

    def test_scan_away_for_a_moment_is_not_read_as_empty(self):
        root = tempfile.mkdtemp(prefix="p3d_away_")
        try:
            os.makedirs(os.path.join(root, "scan", "0", "0", "0"))
            with open(os.path.join(root, "scan", "0", ".zarray"), "w") as f:
                json.dump(dict(zarr_format=2, shape=[8, 8, 16], chunks=[8, 8, 8], dtype="|u1", compressor=None, fill_value=0,
                               order="C", filters=None, dimension_separator="/"), f)
            np.full((8, 8, 8), 7, np.uint8).tofile(os.path.join(root, "scan", "0", "0", "0", "0"))
            src = ArraySource(os.path.join(root, "scan"))
            os.rename(os.path.join(root, "scan"), os.path.join(root, "away"))
            with self.assertRaises(IOError):
                src.read_crop((0, 0, 0), 8)
            os.rename(os.path.join(root, "away"), os.path.join(root, "scan"))
            src = ArraySource(os.path.join(root, "scan"))
            self.assertEqual(int(src.read_crop((0, 0, 0), 8).min()), 7)
            self.assertEqual(int(src.read_crop((0, 0, 8), 8).max()), 0)  # a chunk that is really absent still counts as empty
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_server_away_for_a_while_is_waited_for(self):
        from p3d_entry import volume as V
        clock, sleep, mono, get = [0.0], V.time.sleep, V.time.monotonic, V.urllib.request.urlopen

        def away(*a, **k):
            if clock[0] < 600:
                raise OSError("network is unreachable")
            raise V.urllib.error.HTTPError("u", 404, "absent", None, None)
        try:
            V.time.sleep, V.time.monotonic, V.urllib.request.urlopen = lambda s: clock.__setitem__(0, clock[0] + s), lambda: clock[0], away
            self.assertIsNone(ArraySource._fetch_remote(ArraySource, "http://scan/0/0/0"))
            self.assertGreaterEqual(clock[0], 600)
            clock[0] = -1e6
            with self.assertRaises(OSError):  # not for ever
                ArraySource._fetch_remote(ArraySource, "http://scan/0/0/0")
            self.assertLess(clock[0], -1e6 + 60 * V._AWAY_MIN + 100)
        finally:
            V.time.sleep, V.time.monotonic, V.urllib.request.urlopen = sleep, mono, get

    def test_blank_output_is_reported_and_other_zarrs_are_refused(self):
        umb, root = write_umb(), tempfile.mkdtemp(prefix="p3d_blank_")
        vol = np.random.default_rng(0).integers(1, 255, (24, 24, 24), np.uint8)
        try:
            for name, value in (("blank", np.nan), ("ink", 0.5)):
                s = run_volume(ToySource(vol), Umbilicus(umb), toy_cfg(), 0, 24, os.path.join(root, name), log=lambda *a: None,
                               crop_predictor=lambda c, _: np.full(c.shape, value, np.float32))
                self.assertGreater(s["crops_run"], 50)
                self.assertEqual(s["status"], "INCOMPLETE" if name == "blank" else "ok")
            os.remove(os.path.join(root, "ink", "p3d_entry.json"))
            os.remove(os.path.join(root, "ink", ".p3d_progress.jsonl"))
            with self.assertRaisesRegex(ValueError, "already holds a zarr"):
                run_volume(ToySource(vol), Umbilicus(umb), toy_cfg(), 0, 24, os.path.join(root, "ink"), log=lambda *a: None)
        finally:
            shutil.rmtree(root, ignore_errors=True)
            os.remove(umb)


if __name__ == "__main__":
    unittest.main()
