"""The checks before a run starts: names of settings, centre file. No weights, no scan."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import predict  # noqa: E402
from p3d_entry.config import load_config  # noqa: E402
from p3d_entry.volume import Umbilicus  # noqa: E402


class Start(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def write(self, name, obj):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        return path

    def test_own_config_loads(self):
        load_config(os.path.join(ROOT, "config.json"))

    def test_misspelt_setting_is_refused(self):
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["surfaces"]["varaint"] = "axis"
        with self.assertRaisesRegex(ValueError, "surfaces.varaint"):
            load_config(self.write("a.json", cfg))
        del cfg["surfaces"]["varaint"]
        cfg["redaer"] = {}
        with self.assertRaisesRegex(ValueError, "redaer"):
            load_config(self.write("b.json", cfg))

    def check(self, points, volume=None, z=(0, 1000)):
        umb = Umbilicus(self.write("u.json", {"control_points": [dict(zip("zyx", p)) for p in points], "metadata": {"volume": volume}}))
        src = types.SimpleNamespace(remote=False, root="X/20250728140407-9.362um-1.2m-113keV-masked.zarr", shape=(1000, 600, 700))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            predict.check_centre(umb, src, *z)
        return err.getvalue()

    def test_centre_of_this_scan_is_silent(self):
        self.assertEqual(self.check([(0, 300, 350), (900, 310, 340)], "PHerc0139/20250728140407-9.362um.zarr"), "")
        self.assertEqual(self.check([(0, 300, 350), (900, 310, 340)]), "")

    def test_centre_outside_the_scan_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "20260102150214"):
            self.check([(0, 300, 350), (900, 1310, 340)], "20260102150214-2.399um.zarr")

    def test_centre_of_another_scan_is_named(self):
        self.assertIn("another scan", self.check([(0, 300, 350), (900, 310, 340)], "20260102150214-2.399um.zarr"))

    def test_no_point_in_the_range_is_said(self):
        self.assertIn("no point between", self.check([(0, 300, 350), (100, 310, 340)], z=(500, 1000)))


if __name__ == "__main__":
    unittest.main()
