"""surfaces.complete: torn pieces become whole sheets; off changes nothing. Synthetic layers, no weights, no scan data."""
import contextlib
import copy
import io
import json
import os
import shutil
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from p3d_entry import pipeline as P  # noqa: E402
from p3d_entry import surfaces_complete as SC  # noqa: E402
from p3d_entry.config import load_config  # noqa: E402
from p3d_entry.errors import CropGeometryError  # noqa: E402
from p3d_entry.volume import ArraySource, Umbilicus, ZarrWriter, _run_settings, run_volume  # noqa: E402

TMP = os.path.join(HERE, "_tmp", "complete")
N = 96
STEP = 9.6 / 9.362
CENTRE = (N / 2 - 0.5, 900.0)  # y, x: the layers are crossed along +x
R = np.array([0.0, 0.0, 1.0])
QUIET = dict(log=lambda *a: None)


def cfg(on=None, **surfaces):
    c = dict(cube=N, voxel_size_um=9.362, dense_stride=2, dense_half=0.5, orientation="u,-v",
             surfaces=dict(variant="axis", thr=0.5, max_jump=2.0, min_frac=0.15, min_cols=100, **surfaces),
             slab=dict(step_voxels=STEP, n_planes=21, smooth_sigma=2.0, cut=3.5, min_px=32), painting=dict(half_width=3),
             volume=dict(crop_edge=N, stride=64, output_chunk=[32] * 3, crop_margin=0, blend_floor_voxels=0.5,
                         skip_crop_nonzero_fraction_below=0.001, skip_crop_std_below=0.5, max_failed_crops_before_stop=99))
    if on is not None:
        c["surfaces"]["complete"] = on
    return c


def height(z, y, k):
    """x of layer k: a gentle wave in both directions, 24 voxels between layers"""
    return N / 2 + 24.0 * k + 3.0 * np.sin(z / 30.0) + 4.0 * np.sin(y / 20.0)


def layers(gap=None):
    """Page-finder output of three layers; gap(z, y): no signal there"""
    g = np.arange(N // 2) * 2 + 0.5
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    p = sum(0.98 * np.exp(-0.5 * ((x - height(z, y, k)) / 2.0) ** 2) for k in (-1, 0, 1)) + 1e-4
    if gap is not None:
        p = np.where(gap(z, y), 0.02 * p, p)
    return dict(sheet=np.log(p / (1 - p)).astype(np.float32), face=np.zeros(p.shape, np.float32), stride=2)


def torn(z, y):
    return np.abs(y - N / 2) < 8


def scan():
    return np.random.default_rng(0).integers(60, 200, (N,) * 3).astype(np.uint8)


class Reader:
    takes_need = True

    def __init__(self):
        self.shapes = []

    def predict(self, slab21, need=None):
        self.shapes.append(slab21.shape)
        return slab21.mean(0).astype(np.float32) / 255


def run(c, dense, crop=None, centre=CENTRE, r_axis=R, **kw):
    return P.infer_crop(scan() if crop is None else crop, centre, c, dense=dense, reader=Reader(), r_axis=r_axis, **QUIET, **kw)


class CompleteTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def test_torn_sheets_become_whole(self):
        off, on = run(cfg(False), layers(torn)), run(cfg(True), layers(torn))
        self.assertEqual(off["info"]["counts"]["n_read"], 6)  # each of the three layers in two pieces
        self.assertEqual(on["info"]["surfaces_complete"], dict(sheets=3))
        self.assertEqual(on["info"]["counts"]["n_surfaces_extracted"], 6)
        for it in on["items"]:
            q = it["pos"][it["valid"]]
            d = q[:, 2] - height(q[:, 0], q[:, 1], np.array([-1, 0, 1])[:, None])
            d = d[np.abs(d).mean(1).argmin()]
            inner = ((q > 10) & (q < N - 11)).all(1)
            self.assertLess(np.abs(d[inner]).max(), 2.0)  # on its layer, inside the gap as well
            self.assertTrue((it["nrm"][it["valid"]] @ R > 0.9).all())
        middle = np.isfinite(on["ink"])[20:76, 44:52, 44:52].any(2)
        self.assertTrue(middle.all())
        self.assertFalse(np.isfinite(off["ink"])[20:76, 46:50, 44:52].any())

    def test_same_way_up_as_the_pieces(self):
        """A mirrored sheet would give the reader mirrored letters: rows, columns and normals run as in the pieces."""
        def ways(it):
            p, n, ok = it["pos"], it["nrm"], it["valid"]
            a, b = p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1]
            k = ok[1:, 1:] & ok[:-1, 1:] & ok[1:, :-1] & ok[:-1, :-1]
            c = np.cross(a[k], b[k])
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            return a[k].mean(0), b[k].mean(0), (c * n[:-1, :-1][k]).sum(1)
        for ori in ("u,-v", "v,u"):
            c = dict(cfg(False), orientation=ori), dict(cfg(True), orientation=ori)
            off, on = (run(v, layers(torn))["items"] for v in c)
            row, col, turn = ways(off[0])
            for it in on:
                row1, col1, turn1 = ways(it)
                self.assertGreater(row @ row1, 0.9)
                self.assertGreater(col @ col1, 0.9)
                self.assertTrue((turn1 * np.sign(turn.mean()) > 0.99).all())

    def test_off_is_the_same_as_not_set(self):
        a, b = run(cfg(None), layers(torn)), run(cfg(False), layers(torn))
        self.assertEqual(a["ink"].tobytes(), b["ink"].tobytes())
        self.assertNotIn("surfaces_complete", b["info"])
        self.assertNotIn("A_complete", b["info"]["timings_s"])

        class Scan:
            shape = (1, 2, 3)
        s = [_run_settings(Scan, cfg(v), {}, (0, 0, 0), (1, 2, 3)) for v in (None, False, True)]
        self.assertEqual(s[0], s[1])  # a folder started before the setting existed can be continued
        self.assertEqual(s[2]["surfaces.complete"], True)

    def test_need_box_and_orientation(self):
        whole = run(cfg(True), layers(torn))["ink"]
        lo, hi = (0, 10, 30), (64, 80, 60)
        t = tuple(slice(a, b) for a, b in zip(lo, hi))
        part = run(cfg(True), layers(torn), need_box=(lo, hi))
        np.testing.assert_array_equal(whole[t], part["ink"][t])
        self.assertLess(part["info"]["counts"]["n_read"], 3)
        c = cfg(True)
        for ori in ("u,v", "v,u", "-u,v"):  # the reader here does not care which way a sheet is turned
            c["orientation"] = ori
            np.testing.assert_array_equal(run(c, layers(torn))["ink"], whole)

    def test_empty_crop_and_no_surface(self):
        nothing = dict(sheet=np.full((N // 2,) * 3, -20.0, np.float32), face=None, stride=2)
        for crop in (np.zeros((N,) * 3, np.uint8), scan()):
            r = run(cfg(True), nothing, crop)
            self.assertFalse(np.isfinite(r["ink"]).any())
            self.assertEqual(r["info"]["counts"]["n_read"], 0)
        self.assertEqual(SC.complete_sheets([], nothing["sheet"], R, STEP), [])
        r = run(cfg(True), layers(torn), np.zeros((N,) * 3, np.uint8))  # surfaces, but no scan under them: nothing to read
        self.assertFalse(np.isfinite(r["ink"]).any())

    def test_scan_border(self):
        """Beyond the scan's edge a crop is 0: a sheet is continued up to the edge, never beyond it."""
        crop = scan()
        crop[:, 60:] = 0
        d = layers(torn)
        d["sheet"][:, 30:] = -9.0
        r = run(cfg(True), d, crop)
        ink = np.isfinite(r["ink"])
        self.assertTrue(ink[20:76, 20:55, 30:66].any(2).all())
        self.assertFalse(ink[:, 66:].any())  # planes along a tilted normal reach a few voxels over the edge

    def test_scroll_centre_in_the_crop(self):
        inside = (40.0, 50.0)
        r_axis = np.array([0.0, -7.5, 2.5]) / np.hypot(7.5, 2.5)
        off, on = (run(cfg(v), layers(torn), centre=inside, r_axis=r_axis) for v in (False, True))
        self.assertEqual(on["ink"].tobytes(), off["ink"].tobytes())
        self.assertIn("scroll centre", on["info"]["surfaces_complete"]["not_joined"])
        with self.assertRaises(CropGeometryError):  # as without the step: no depth axis at all
            run(cfg(True), layers(torn), centre=((N - 1) / 2,) * 2)
        self.assertTrue(SC.holds_centre((0, N - 1), N))
        self.assertFalse(SC.holds_centre((-3, 5), N) or SC.holds_centre((5, N + 3), N))
        with self.assertRaisesRegex(ValueError, "r_axis"):  # centre line missing
            run(cfg(True), layers(torn), r_axis=None)

    def test_not_solvable_keeps_the_pieces(self):
        d = layers(torn)
        d["sheet"][0, 0, 0] = np.nan
        with self.assertRaises(CropGeometryError):
            SC.complete_sheets([1], d["sheet"], R, STEP)
        with self.assertRaises(CropGeometryError):
            SC.complete_sheets([1], layers()["sheet"], R * 0, STEP)
        s, _, _ = P.stage_a(layers(torn), N, CENTRE, cfg(), r_axis=R, **QUIET)
        got, info = P.join_and_complete(s, d, N, CENTRE, cfg(True), R, **QUIET)
        self.assertIs(got, s)
        self.assertIn("not finite", info["not_joined"])

    def test_flat_layers_in_a_z_plane(self):
        """The in-plane axis along z does not exist there; a second one is used."""
        d = layers()
        s = np.moveaxis(d["sheet"], 2, 0)
        r = np.array([1.0, 0.0, 0.0])
        g = SC.depth_function(1 / (1 + np.exp(-s)), r)
        self.assertTrue(np.isfinite(g["phi"]).all())
        self.assertGreater(g["n0"] @ r, 0.9)
        n0, e1, e2 = SC._axes(np.broadcast_to(np.float32([1, 0, 0]), (4, 4, 4, 3)), np.ones((4, 4, 4), np.float32), r)
        np.testing.assert_allclose(np.stack([n0, e1, e2]) @ np.stack([n0, e1, e2]).T, np.eye(3), atol=1e-6)

    def test_setting_is_checked(self):
        self.assertFalse(SC.completes_sheets({}))
        self.assertTrue(SC.completes_sheets(cfg(True)))
        for bad in (None, 1, "true", "false", dict(on=True)):
            with self.assertRaises(ValueError):
                SC.completes_sheets(cfg(bad) if bad is not None else dict(surfaces=dict(complete=None)))
        for key, bad in (("dense_stride", 4), ("dense_half", 0.0)):
            with self.assertRaises(ValueError):
                SC.completes_sheets(dict(cfg(True), **{key: bad}))
        c = cfg(True)
        c["volume"]["crop_edge"] = 100
        with self.assertRaises(ValueError):
            SC.completes_sheets(c)
        shipped = load_config(os.path.join(os.path.dirname(HERE), "config.json"))
        self.assertIsInstance(SC.completes_sheets(shipped), bool)

    def test_crop_is_refused_before_the_page_finder(self):
        """A wrong setting or crop size: one crop stops before the page-finder runs, predict.py crop before a model is loaded."""
        class Finder:
            calls = 0

            def predict(self, raw):
                Finder.calls += 1
                return layers(torn)
        odd = np.zeros((100,) * 3, np.uint8)
        for c, crop in ((cfg("yes"), scan()), (cfg(1), scan()), (cfg(True), odd), (cfg(True), odd[:40, :40, :40])):
            with self.assertRaisesRegex(ValueError, "surfaces.complete"):
                run(c, None, crop, pagefinder=Finder())
        self.assertEqual(Finder.calls, 0)
        run(cfg(True), None, pagefinder=Finder())
        self.assertEqual(Finder.calls, 1)

        import predict
        os.makedirs(TMP, exist_ok=True)

        class Loaded(Exception):
            pass

        def go(c, crop):
            conf, cube = os.path.join(TMP, "crop.json"), os.path.join(TMP, "crop.npy")
            with open(conf, "w", encoding="utf-8") as f:
                json.dump(dict(c, page_finder=dict(body_checkpoint="none", head_checkpoint="none")), f)
            np.save(cube, crop)
            argv = ["predict.py", "crop", "--config", conf, "--crop", cube, "--centre-yx", "0", "900", "--out", os.path.join(TMP, "crop")]
            with mock.patch.object(sys, "argv", argv), mock.patch("p3d_entry.pagefinder.PageFinder", side_effect=Loaded), \
                    contextlib.redirect_stdout(io.StringIO()):
                predict.main()
        for c, crop in ((cfg("yes"), scan()), (cfg(True), odd)):
            with self.assertRaisesRegex(ValueError, "surfaces.complete"):
                go(c, crop)
        for c, crop in ((cfg(True), scan()), (cfg(False), odd)):  # allowed: goes on to load the page-finder
            with self.assertRaises(Loaded):
                go(c, crop)

    def test_volume_helpers_restart_and_split(self):
        """Switched on, a run gives the same bytes with helper processes, and its folder cannot be continued switched off."""
        shutil.rmtree(TMP, ignore_errors=True)
        z, y, x = np.meshgrid(np.arange(160), np.arange(160), np.arange(160), indexing="ij")
        vol = np.clip(100 + 90 * np.cos(2 * np.pi * (x - 0.1 * y - 3 * np.sin(z / 30.0)) / 24.0), 1, 255)
        vol = np.where((np.abs(y - 60) < 6) & (vol > 100), 100, vol).astype(np.uint8)
        path = os.path.join(TMP, "scan-9.362um.zarr")
        ZarrWriter(path, vol.shape, chunk=(32,) * 3).write_region((0, 0, 0), vol)
        umb = Umbilicus.__new__(Umbilicus)
        umb.z, umb.y, umb.x, umb.meta, umb._lines = np.array([0.0, 200.0]), np.full(2, 80.0), np.full(2, 900.0), None, {}

        class Finder:
            def predict(self, raw):
                m = raw.reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean((1, 3, 5)).astype(np.float32)
                return dict(sheet=(m - 130) / 10, face=np.zeros_like(m))

        def go(name, on=True, z=(0, 160), **kw):
            out = os.path.join(TMP, name)
            run_volume(ArraySource(path), umb, cfg(on), *z, out, reader=Reader(), pagefinder=Finder(), **QUIET, **kw)
            with open(os.path.join(out, "p3d_entry.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["settings"].get("surfaces.complete"), True if on else None)
            return ArraySource(out).read_crop((0, 0, 0), 160)[:z[1] - z[0]]
        one = go("one")
        np.testing.assert_array_equal(go("two", workers=2), one)
        np.testing.assert_array_equal(np.concatenate([go("a", z=(0, 70)), go("b", z=(70, 160))]), one)
        self.assertGreater((one > 0).mean(), (go("off", on=False) > 0).mean())
        with self.assertRaisesRegex(ValueError, "surfaces.complete"):
            go("one", on=False)
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(cfg(True))
            bad["surfaces"]["complete"] = "yes"
            run_volume(ArraySource(path), umb, bad, 0, 160, os.path.join(TMP, "bad"), reader=Reader(), pagefinder=Finder(), **QUIET)
        self.assertFalse(os.path.exists(os.path.join(TMP, "bad", "p3d_entry.json")))  # before any work


if __name__ == "__main__":
    unittest.main()
