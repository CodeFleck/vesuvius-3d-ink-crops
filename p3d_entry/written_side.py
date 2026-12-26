"""Which way up is this crop? The written side of papyrus has fibres that run around the roll, the back has fibres along the
scroll's axis. Uses only the crop's own voxels and the centre line.

Why: the side is otherwise taken from "the written side faces the centre", and where a sheet runs almost straight at the centre
that is a coin toss, so whole crops were read from the back. Here every sheet of the crop votes; the crop is turned only if its
sheets are that unclear (|cosine| of normal and centre direction under surfaces.fibre_side_max_cos) and the vote is against us."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

PARAMS = dict(s_grad=1.5, s_hp=4.0, d0=0, d1=3, s_lat=6.0)


def _faces(S, valid, mid, s_lat):
    """per column: subvoxel faces (lo, hi) of the bright run nearest plane `mid` of a laterally smoothed stack."""
    w = ndimage.gaussian_filter(valid.astype(np.float32), s_lat)
    M = np.stack([ndimage.gaussian_filter(np.where(valid, p, 0).astype(np.float32), s_lat) / np.maximum(w, 1e-6) for p in S])
    D = len(M)
    v = M[:, valid][:, ::7]
    lo_v, hi_v = np.percentile(v, 8), np.percentile(v, 85)
    thr = 0.5 * (lo_v + hi_v)
    on = M > thr
    idx = np.arange(D)[:, None, None]
    # nearest "on" plane to mid
    dist = np.where(on, np.abs(idx - mid), 10 ** 6)
    c = dist.argmin(0)
    found = dist.min(0) <= 6
    off_below = np.where(~on & (idx < c[None]), idx, -1).max(0)       # last off plane under the run
    off_above = np.where(~on & (idx > c[None]), idx, D).min(0)        # first off plane over the run
    ok = found & valid & (off_below >= 0) & (off_above < D)
    a0, a1 = np.clip(off_below, 0, D - 2), np.clip(off_above, 1, D - 1)
    take = lambda i: np.take_along_axis(M, i[None], 0)[0]
    lo = a0 + (thr - take(a0)) / np.maximum(take(a0 + 1) - take(a0), 1e-3)
    hi = a1 - (thr - take(a1)) / np.maximum(take(a1 - 1) - take(a1), 1e-3)
    thick = hi - lo
    ok &= (thick >= 3) & (thick <= 18)
    return lo, hi, ok, float(hi_v - lo_v)


def _sample(S, z):
    D = len(S)
    z = np.clip(z, 0, D - 1.001)
    i = z.astype(np.int64)
    f = z - i
    a = np.take_along_axis(S, i[None], 0)[0].astype(np.float32)
    b = np.take_along_axis(S, i[None] + 1, 0)[0].astype(np.float32)
    return a * (1 - f) + b * f


def tensor(img, mask, axis, s_grad, s_hp):
    """structure tensor of one layer in the (axis, across) frame: (Jaa, Jcc, Jac) sums over the mask."""
    m = mask.astype(np.float32)
    im = np.where(mask, img, 0).astype(np.float32)
    base = ndimage.gaussian_filter(im, s_hp) / np.maximum(ndimage.gaussian_filter(m, s_hp), 1e-6)
    hp = np.where(mask, img - base, 0).astype(np.float32)
    gr = ndimage.gaussian_filter(hp, s_grad, order=(1, 0))
    gc = ndimage.gaussian_filter(hp, s_grad, order=(0, 1))
    core = ndimage.binary_erosion(mask, iterations=max(int(round(2 * s_grad)), 1))
    ar, ac = axis
    ga = gr[core] * ar + gc[core] * ac
    gx = -gr[core] * ac + gc[core] * ar
    return float((ga.astype(np.float64) ** 2).sum()), float((gx.astype(np.float64) ** 2).sum()), float((ga.astype(np.float64) * gx).sum()), int(core.sum())


def fibre_side(slab, axis=(1.0, 0.0), mid=None, valid=None, params=None, min_px=1500):
    p = dict(PARAMS, **(params or {}))
    S = np.asarray(slab)
    mid = (len(S) - 1) / 2.0 if mid is None else mid
    ax = np.asarray(axis, float)
    ax = ax / np.linalg.norm(ax)
    if valid is None:
        valid = (S > 0).mean(0) > 0.9
    out = dict(score=0.0, side=0, conf=0.0, null45=0.0, n_px=0, thick=0.0, h_plus=0.0, h_minus=0.0, contrast=0.0)
    if valid.sum() < min_px:
        return out
    lo, hi, ok, contrast = _faces(S, valid, mid, p["s_lat"])
    out["contrast"] = contrast
    if ok.sum() < min_px:
        return out
    hs = {}
    for name, base, sg in (("plus", hi, -1), ("minus", lo, 1)):
        acc = np.zeros(3)
        n = 0
        half = 0.5 * (hi - lo)
        for d in range(p["d0"], p["d1"] + 1):
            m = ok & (half >= d - 0.5)             # never cross the middle of the sheet
            if m.sum() < min_px:
                continue
            a, c, x, k = tensor(_sample(S, base + sg * d), m, ax, p["s_grad"], p["s_hp"])
            t = a + c
            if t <= 0:
                continue
            acc += np.array([(a - c) / t, 2 * x / t, 1.0])
            n += k
        if acc[2] == 0:
            return out
        hs[name] = acc[:2] / acc[2]
    score = float(hs["plus"][0] - hs["minus"][0])
    out.update(score=score, side=int(np.sign(score)), conf=abs(score), null45=float(hs["plus"][1] - hs["minus"][1]),
               n_px=int(ok.sum()), thick=float(np.median((hi - lo)[ok])), h_plus=float(hs["plus"][0]), h_minus=float(hs["minus"][0]))
    return out


def upside_down(items, slabs, axis_dir, r_axis, max_cos, min_vote=0.0):
    """items: stage B's surfaces, slabs: their planes (cut to the valid box). -> (turn?, info)"""
    if not np.isfinite(np.r_[np.asarray(axis_dir, float), np.asarray(r_axis, float)]).all():
        return False, dict(fibre_vote=None)
    n = f = c = 0.0
    items = [x for x in items if x["valid"].any()]
    if len(items) != len(slabs):
        raise ValueError(f"{len(items)} surfaces but {len(slabs)} slabs")
    for x, b in zip(items, slabs):
        v = x["valid"]
        i, j = np.nonzero(v.any(1))[0], np.nonzero(v.any(0))[0]
        p = x["pos"][i[0]:i[-1] + 1, j[0]:j[-1] + 1]
        e = [np.nanmean(np.diff(p, axis=a), (0, 1)) for a in (0, 1)]
        a = [float(np.dot(axis_dir, q) / np.linalg.norm(q)) for q in e]
        if np.hypot(*a) < 0.2:  # the axis runs through the sheet: no fibre direction to compare with
            continue
        r = fibre_side(b, a, mid=(len(b) - 1) / 2.0)
        w = r["n_px"]
        if not (w and np.isfinite(r["score"])):
            continue
        n, f = n + w, f + w * r["score"]
        c += w * float(np.nanmean(x["nrm"].reshape(-1, 3), 0) @ np.asarray(r_axis))
    if n == 0:
        return False, dict(fibre_vote=None)
    return bool(abs(c / n) < max_cos and f / n < -min_vote), dict(fibre_vote=round(f / n, 4), centre_cos=round(c / n, 4))
