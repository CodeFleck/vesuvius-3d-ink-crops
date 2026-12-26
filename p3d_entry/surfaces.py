"""Surfaces from the page-finder's dense sheet output.

The geometric model, all in the crop's own frame:
  * p = sigmoid(sheet logit). A sheet is a thin bright ridge of p; several windings can cross one crop.
  * r is the unit vector from the crop centre toward the scroll centre line at that z, supplied by the
    umbilicus; u = z and v = r x z. The written side is taken as +r (toward the scroll centre).
  * p is resampled onto a (u, v, d) grid with spacing 2 voxels in u and v and 1 voxel in d.
  * per (u,v) column, local maxima of p along d above a threshold, sub-voxel by a parabola.
  * greedy region growing links a neighbour's maximum when |delta d| <= max_jump; a region with at
    least min_cols columns is a surface.
"""
from __future__ import annotations

import collections

import numpy as np
from scipy import ndimage
from scipy.special import expit

from .errors import CropGeometryError

DEFAULT_CUBE = 192
DEFAULT_STRIDE = 2
DEFAULT_HALF = 0.5
THR = 0.5
MAX_JUMP = 2.0
MIN_FRAC = 0.15
MIN_COLS = 100


def frame(origin_zyx, cube=DEFAULT_CUBE, centre_yx=None):
    """Crop frame: centre, depth axis r toward the scroll centre (y, x), in-plane axes u = z and v = r x z."""
    if centre_yx is None:
        raise ValueError("centre_yx is required")
    c = np.asarray(origin_zyx, np.float64) + (cube - 1) / 2.0
    r = np.array([0.0, centre_yx[0] - c[1], centre_yx[1] - c[2]], np.float64)
    n = np.linalg.norm(r)
    if n == 0:
        raise CropGeometryError("scroll centre equals the crop centre; the depth axis is undefined")
    r /= n
    u = np.array([1.0, 0.0, 0.0])
    v = np.cross(r, u)
    v /= np.linalg.norm(v)
    assert abs(np.dot(u, v)) < 1e-12 and abs(np.dot(u, r)) < 1e-12
    assert np.allclose(np.cross(u, v), r)
    return dict(centre=c, r=r, u=u, v=v)


def grids(cube=DEFAULT_CUBE, du=2, dv=2, dd=1):
    """Column offsets (u, v) and depth offsets (d) in voxels from the crop centre, covering the cube diagonal."""
    half = (cube - 1) / 2.0
    nu = 2 * int(np.ceil(half / du)) + 1
    nv = 2 * int(np.ceil(half * np.sqrt(2) / dv)) + 1
    nd = 2 * int(np.ceil(half * np.sqrt(2) / dd)) + 1
    u = (np.arange(nu) - (nu - 1) / 2.0) * du
    v = (np.arange(nv) - (nv - 1) / 2.0) * dv
    d = (np.arange(nd) - (nd - 1) / 2.0) * dd
    return u.astype(np.float32), v.astype(np.float32), d.astype(np.float32)


def resample(p, origin_zyx, fr, u, v, d, stride=DEFAULT_STRIDE, half=DEFAULT_HALF):
    """p (dense grid: index i at local voxel stride*i+half) on the (u,v,d) grid, trilinear, NaN outside."""
    nu, nv, nd = len(u), len(v), len(d)
    uu, vv, dd = u.astype(np.float64), v.astype(np.float64), d.astype(np.float64)
    ou = uu[None, :, None, None] * fr["u"][None, None, None, :]
    ov = vv[None, None, :, None] * fr["v"][None, None, None, :]
    od = dd[:, None, None, None] * fr["r"][None, None, None, :]
    loc = fr["centre"][None, None, None, :] + od + ou + ov
    gi = (loc - np.asarray(origin_zyx, np.float64) - half) / stride
    coords = [np.ascontiguousarray(gi[..., 0], np.float32).ravel(),
              np.ascontiguousarray(gi[..., 1], np.float32).ravel(),
              np.ascontiguousarray(gi[..., 2], np.float32).ravel()]
    out = ndimage.map_coordinates(np.asarray(p, np.float32), coords, order=1, mode="constant", cval=np.nan, prefilter=False)
    return out.reshape(nd, nu, nv).transpose(1, 2, 0).astype(np.float32)


def sample_dense(a, pts, stride=DEFAULT_STRIDE, half=DEFAULT_HALF):
    """Trilinear sample of a dense grid at crop-local zyx points; NaN outside."""
    from scipy.ndimage import map_coordinates
    g = np.asarray(pts, np.float64)
    if g.ndim != 2 or g.shape[1] != 3:
        raise ValueError(f"pts must be (P,3), got {g.shape}")
    co = (g - half) / float(stride)
    return map_coordinates(np.asarray(a, np.float32), [co[:, 0], co[:, 1], co[:, 2]], order=1, mode="constant", cval=np.nan, prefilter=False)


def column_maxima(P, thr=THR):
    """Per column the local maxima of p along d above thr, sub-voxel by a parabola.

    Returns (peaks, n_peaks): peaks is a list per flat column index of (d_offset, peak_value),
    strongest first."""
    nu, nv, nd = P.shape
    D = P.reshape(nu * nv, nd)
    core = D[:, 1:-1]
    lm = np.isfinite(core) & (core > thr) & (core > D[:, :-2]) & (core >= D[:, 2:])
    cj, cc = np.nonzero(lm)
    peaks = [[] for _ in range(nu * nv)]
    if not len(cj):
        return peaks, 0
    ci = cc + 1
    y0 = D[cj, ci - 1].astype(np.float64)
    y1 = D[cj, ci].astype(np.float64)
    y2 = D[cj, ci + 1].astype(np.float64)
    den = y0 - 2.0 * y1 + y2
    good = np.abs(den) > 1e-9
    off = np.where(good, 0.5 * (y0 - y2) / np.where(good, den, 1.0), 0.0)
    off = np.clip(off, -0.5, 0.5)
    d_off = (ci + off) - (nd - 1) / 2.0
    order = np.lexsort((ci, cj))
    for k in order:
        peaks[int(cj[k])].append((float(d_off[k]), float(y1[k])))
    for j in range(len(peaks)):
        peaks[j].sort(key=lambda t: -t[1])
    return peaks, int(len(cj))


def extract_surfaces(P, thr=THR, max_jump=MAX_JUMP, min_frac=MIN_FRAC, min_cols=MIN_COLS):
    """Greedy region growing over the column maxima. Returns (surfaces, info).

    Each surface is a height map d[u,v] (NaN = no column), mean_p, n_columns, frac, dominant.
    `min_frac` only flags dominant surfaces; it never drops one."""
    nu, nv, nd = P.shape
    peaks, n_peaks = column_maxima(P, thr)
    valid = np.isfinite(P).any(2).ravel()
    n_valid = int(valid.sum())
    info = dict(n_valid_columns=n_valid, n_peaks=n_peaks, kept=0, dropped_fragment=0)
    if not n_peaks:
        return [], info
    seeds = sorted(((pv, j, t) for j, pk in enumerate(peaks) for t, (dd, pv) in enumerate(pk)), key=lambda s: -s[0])
    used = [set() for _ in range(nu * nv)]
    out = []
    for pv0, j0, t0 in seeds:
        if t0 in used[j0]:
            continue
        used[j0].add(t0)
        col = {j0: peaks[j0][t0]}
        dq = collections.deque([(j0, peaks[j0][t0][0])])
        while dq:
            cj, cd = dq.popleft()
            a, b = divmod(cj, nv)
            nbs = []
            if a > 0:
                nbs.append(cj - nv)
            if a < nu - 1:
                nbs.append(cj + nv)
            if b > 0:
                nbs.append(cj - 1)
            if b < nv - 1:
                nbs.append(cj + 1)
            for nb in nbs:
                if nb in col:
                    continue
                best, bestt = None, None
                for tt, (dd, pp) in enumerate(peaks[nb]):
                    if tt in used[nb]:
                        continue
                    if abs(dd - cd) <= max_jump and (best is None or abs(dd - cd) < abs(best - cd)):
                        best, bestt = dd, tt
                if best is None:
                    continue
                used[nb].add(bestt)
                col[nb] = peaks[nb][bestt]
                dq.append((nb, best))
        if len(col) < min_cols:
            info["dropped_fragment"] += 1
            continue
        h = np.full((nu, nv), np.nan, np.float32)
        for jj, (dd, pp) in col.items():
            a, b = divmod(jj, nv)
            h[a, b] = dd
        frac = len(col) / max(1, n_valid)
        out.append(dict(d=h, n_columns=len(col), mean_p=float(np.mean([pp for _dd, pp in col.values()])),
                        frac=frac, dominant=bool(frac >= min_frac)))
        info["kept"] += 1
    out.sort(key=lambda s: -s["mean_p"])
    return out, info


def surface_points_zyx(d, fr, u, v):
    """Volume coordinates (z, y, x) of every column of one height map d [nu, nv] (NaN = no point)."""
    a, b = np.nonzero(np.isfinite(d))
    dd = d[a, b].astype(np.float64)
    return (fr["centre"][None, :] + dd[:, None] * fr["r"][None, :]
            + u[a].astype(np.float64)[:, None] * fr["u"][None, :] + v[b].astype(np.float64)[:, None] * fr["v"][None, :])


def stage_a_surfaces(dense, n, centre_yx, cfg=None, face_orient=False, log=print):
    """Dense sheet/face arrays -> list of surfaces in crop-local zyx coordinates.

    Each surface: pts (P,3), n_columns, mean_p, frac, dominant, face_cos. face_cos > 0 means the
    page-finder's face output puts the written side toward the scroll centre (+r)."""
    sc = (cfg or {}).get("surfaces", {})
    fr = frame(np.zeros(3), cube=n, centre_yx=tuple(float(v) for v in centre_yx))
    u, v, d = grids(cube=n)
    P = resample(expit(np.asarray(dense["sheet"], np.float32)), np.zeros(3, np.int32), fr, u, v, d,
                 stride=int(dense["stride"]))
    sfs, info = extract_surfaces(P, thr=float(sc.get("thr", THR)), max_jump=float(sc.get("max_jump", MAX_JUMP)),
                                 min_frac=float(sc.get("min_frac", MIN_FRAC)), min_cols=int(sc.get("min_cols", MIN_COLS)))
    out = []
    for sf in sfs:
        pts = surface_points_zyx(sf["d"], fr, u, v)
        fc = None
        if dense.get("face") is not None and len(pts):
            fp = sample_dense(dense["face"], pts + 1.5 * fr["r"][None, :], int(dense["stride"]))
            fm = sample_dense(dense["face"], pts - 1.5 * fr["r"][None, :], int(dense["stride"]))
            ok = np.isfinite(fp) & np.isfinite(fm)
            if ok.sum() >= 10:
                fc = float(np.mean(expit(fp[ok])) - np.mean(expit(fm[ok])))
        out.append(dict(pts=pts, n_columns=int(sf["n_columns"]), mean_p=float(sf["mean_p"]), frac=float(sf["frac"]),
                        dominant=bool(sf["dominant"]), face_cos=fc))
    if face_orient:
        log(f"  A face-orient: {sum(1 for s in out if s['face_cos'] is not None and s['face_cos'] < 0)} surface(s) would flip")
    log(f"  A surfaces: {len(out)} extracted ({info['n_peaks']} peaks over {info['n_valid_columns']} valid columns)")
    return out, fr, info
