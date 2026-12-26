"""written_side.py and its place in the pipeline: synthetic fibres, no weights, no scan data."""
import copy, os, sys, unittest
from unittest import mock
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from p3d_entry import pipeline as P, written_side as WS  # noqa: E402
import test_surfaces_complete as T  # noqa: E402
N = T.N; AX = np.array([1.0, 0.0, 0.0]); LOW = np.array([0.0, np.sqrt(1 - .2 ** 2), .2])   # sheets cross x; the centre direction is nearly along them


def fibred(sign=1, noise=5):
    """three layers across x. Side facing +x carries fibres along y (around the axis) if sign = 1, along z if sign = -1; the other side the reverse"""
    z, y, x = np.meshgrid(*[np.arange(N)] * 3, indexing="ij"); v = np.full((N,) * 3, 30.0)
    for k in (-1, 0, 1):
        d = x - T.height(z, y, k); on = np.abs(d) <= 5; front = d * sign > 0
        v[on] = (150 + 40 * np.where(front, np.sin(2 * np.pi * z / 7.0), np.sin(2 * np.pi * y / 7.0)))[on]
    return (v + np.random.default_rng(0).normal(0, noise, v.shape)).clip(1, 255).astype(np.uint8)


def go(crop, r=LOW, mc=0.4, reader=None, dense=None, **kw):
    c = T.cfg(True); c["surfaces"]["fibre_side_max_cos"] = mc
    kw.setdefault("axis_dir", AX)
    return P.infer_crop(crop, T.CENTRE, c, dense=dense or T.layers(), reader=reader or T.Reader(), r_axis=r, log=lambda *a: None, **kw)


def same(t, a, b):
    np.testing.assert_array_equal(a["ink"], b["ink"]); np.testing.assert_array_equal(a["surfaces"], b["surfaces"]); np.testing.assert_array_equal(a["nrm"], b["nrm"])


class Side(unittest.TestCase):
    def test_vote_sign(self):
        for s in (1, -1):
            i = go(fibred(s), mc=1e-9)["info"]["surfaces_complete"]
            self.assertGreater(s * i["fibre_vote"], 0.2, i); self.assertAlmostEqual(i["centre_cos"], .2, delta=.08)

    def test_turned_is_the_program_with_the_opposite_direction(self):
        a = go(fibred(-1)); self.assertTrue(a["info"]["surfaces_complete"]["turned"])
        same(self, a, go(fibred(-1), r=-LOW, mc=0.0)); self.assertLess((a["nrm"][:, 2]).mean(), -.8)

    def test_right_side_and_clear_side_untouched(self):
        same(self, go(fibred(1)), go(fibred(1), mc=0.0))
        same(self, go(fibred(-1), r=T.R), go(fibred(-1), r=T.R, mc=0.0))

    def test_switch_off_never_calls_it(self):
        with mock.patch.object(WS, "upside_down", side_effect=AssertionError):
            go(fibred(-1), mc=0.0); go(fibred(-1), axis_dir=None)

    def test_repeatable_and_need_box_does_not_change_the_side(self):
        a, b = go(fibred(-1)), go(fibred(-1)); same(self, a, b)
        c = go(fibred(-1), need_box=((0, 0, 0), (32, 32, 32)))
        self.assertEqual(a["info"]["surfaces_complete"]["fibre_vote"], c["info"]["surfaces_complete"]["fibre_vote"]); m = np.s_[:32, :32, :32]
        np.testing.assert_array_equal(np.nan_to_num(a["ink"][m], nan=-1), np.nan_to_num(c["ink"][m], nan=-1))

    def test_flat_noise_empty_and_bad_axis_leave_the_side(self):
        z = np.zeros((N,) * 3, np.uint8); go(z)
        go(np.full((N,) * 3, 120, np.uint8))
        a = go(fibred(-1), axis_dir=np.array([np.nan] * 3)); self.assertFalse(a["info"]["surfaces_complete"]["turned"])
        a = go(fibred(-1), axis_dir=np.array([0.0, 0, 1])); self.assertIsNone(a["info"]["surfaces_complete"]["fibre_vote"])

    def test_helpers_and_restarted_blocks_give_the_same_volume(self):
        import test_workers as TW, copy
        c = copy.deepcopy(TW.CFG); c["surfaces"].update(complete=True, fibre_side_max_cos=0.4); W = TW.WorkersTest; W.setUpClass(); w = W("test_same_output_and_restart"); logs = []
        try:
            with mock.patch.object(TW, "CFG", c):
                kw = dict(centre=(900.0, 60.0)); a, b = w.run_it("s0", 0, **kw)[1], w.run_it("s2", 2, **kw)[1]
                c["surfaces"]["fibre_side_max_cos"] = 0.0; off = w.run_it("off", 0, **kw)[1]
        finally:
            W.tearDownClass()
        self.assertEqual(a, b); self.assertNotEqual(a, off); self.assertGreater(len(a), 20)

    def test_crop_that_holds_the_centre_is_left_alone(self):
        with mock.patch.object(WS, "upside_down", side_effect=AssertionError("must not vote")):
            c = T.cfg(True); c["surfaces"]["fibre_side_max_cos"] = 0.4
            P.infer_crop(fibred(-1), (20.0, 60.0), c, dense=T.layers(), reader=T.Reader(), r_axis=LOW, axis_dir=AX, log=lambda *a: None)

    def test_weak_vote_does_not_turn(self):
        c = T.cfg(True); c["surfaces"].update(fibre_side_max_cos=0.4, fibre_side_min_vote=9.0)
        a = P.infer_crop(fibred(-1), T.CENTRE, c, dense=T.layers(), reader=T.Reader(), r_axis=LOW, axis_dir=AX, log=lambda *a: None)
        self.assertFalse(a["info"]["surfaces_complete"]["turned"])

    def test_no_pixels_no_vote(self):
        self.assertEqual(WS.upside_down([], [], AX, LOW, .4)[0], False)
        x = dict(valid=np.ones((40, 40), bool), pos=np.stack(list(np.meshgrid(np.arange(40.), np.arange(40.), indexing="ij")) + [np.zeros((40, 40))], -1), nrm=np.tile([0., 0, 1], (40, 40, 1)))
        t, i = WS.upside_down([x], [np.full((21, 40, 40), 9, np.uint8)], AX, LOW, .4); self.assertFalse(t); self.assertIsNone(i["fibre_vote"])

    def test_an_empty_surface_among_good_ones(self):
        """a surface without a valid pixel has no slab in the recorder: the pairs must not shift, nor crash"""
        g = go(fibred(-1)); it = g["items"][0]; e = dict(it, valid=np.zeros_like(it["valid"]))
        a, b = np.nonzero(it["valid"].any(1))[0], np.nonzero(it["valid"].any(0))[0]
        WS.upside_down([e, it], [np.full((21, a[-1] - a[0] + 1, b[-1] - b[0] + 1), 9, np.uint8)], AX, LOW, .4)

    def test_an_error_in_the_vote_does_not_lose_the_crop(self):
        with mock.patch.object(WS, "fibre_side", side_effect=ValueError("boom")):
            a = go(fibred(-1))
        same(self, a, go(fibred(-1), mc=0.0))


if __name__ == "__main__":
    unittest.main(verbosity=1)
