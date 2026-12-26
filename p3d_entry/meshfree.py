"""Geometry helpers: surface points -> 21-plane slab, orientation, painting ink into the crop grid."""
from __future__ import annotations

import numpy as np

from .errors import CropGeometryError

STEP = 9.6 / 9.362          # 1.0254 voxels: slab plane spacing and in-plane pitch at 9.362 um
NPL = 21
SMOOTH_SIGMA = 2.0


def orient_img(a, ori, lead=0):
    """Apply the reader raster orientation to an array whose image axes are (lead, lead+1)."""
    if ori["transpose"]:
        a = np.swapaxes(a, lead, lead + 1)
    if ori["flip0"]:
        a = np.flip(a, lead)
    if ori["flip1"]:
        a = np.flip(a, lead + 1)
    return np.ascontiguousarray(a)


def parse_orient(s):
    """'u,-v' -> orientation dict (rows = +u, columns = -v); accepts any +-u/+-v pair, once each."""
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2 or any(not p for p in parts):
        raise ValueError(f"--orient {s!r}: expected two axes separated by a comma, e.g. 'u,-v'")
    ax = [p.lstrip("+-").lower() for p in parts]
    if sorted(ax) != ["u", "v"]:
        raise ValueError(f"--orient {s!r}: the two axes must be u and v, once each")
    sg = [-1 if p.startswith("-") else 1 for p in parts]
    return dict(transpose=bool(ax[0] == "v"), flip0=bool(sg[0] < 0), flip1=bool(sg[1] < 0), row_axis=ax[0], col_axis=ax[1],
                sign_row=sg[0], sign_col=sg[1])


def smooth_nan(h, sigma=SMOOTH_SIGMA):
    from scipy.ndimage import gaussian_filter
    m = np.isfinite(h)
    num = gaussian_filter(np.where(m, h, 0.0).astype(np.float64), sigma, mode="constant")
    den = gaussian_filter(m.astype(np.float64), sigma, mode="constant")
    out = np.where(m & (den > 1e-3), num / np.maximum(den, 1e-6), np.nan)
    return out


def slab_from_points(pts, r, vol, origin, shift=0.0, cut=3.5, step=STEP, n_planes=NPL, smooth_sigma=SMOOTH_SIGMA, want=None):
    """One surface's points -> its own local frame, height field, 21 planes sampled from the crop voxels.

    pts (M,3) zyx; n0 = smallest principal axis of the points, oriented toward the scroll centre
    (n0 . r > 0 = written side); e1 = z projected into the plane, e2 = n0 x e1. The points are
    interpolated onto a regular grid of pitch `step` voxels in that plane and kept where a point
    lies within `cut` voxels in-plane; the height is smoothed, the normal from its gradient, and
    `n_planes` planes are sampled along it from `vol` (the crop). `want(valid, pos, n)` false: None is returned before that."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree, QhullError
    if len(pts) < 3 or not np.isfinite(pts).all():
        raise CropGeometryError(f"surface with {len(pts)} points, or points that are not finite")
    c0 = pts.mean(0)
    X = pts - c0
    wv, Vv = np.linalg.eigh(X.T @ X)
    n0 = Vv[:, 0]
    if n0 @ r < 0:
        n0 = -n0
    e1 = np.array([1.0, 0, 0]) - n0[0] * n0
    if np.linalg.norm(e1) < 1e-6:  # a surface lying exactly in a z plane
        e1 = np.array([0.0, 1.0, 0]) - n0[1] * n0
    if not np.linalg.norm(e1) >= 1e-6:
        raise CropGeometryError(f"no in-plane axis for surface normal {n0.tolist()}")
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)
    a_, b_, h_ = X @ e1, X @ e2, X @ n0
    aa = np.arange(a_.min(), a_.max() + 1e-6, step)
    bb = np.arange(b_.min(), b_.max() + 1e-6, step)
    if len(aa) < 2 or len(bb) < 2:
        raise CropGeometryError(f"surface only {len(aa)} x {len(bb)} pixels: no normals possible")
    AA, BB = np.meshgrid(aa, bb, indexing="ij")
    ab = np.stack([a_, b_], 1)
    key = np.rint(ab * 2).astype(np.int64)
    _, first = np.unique(key[:, 0] * 100003 + key[:, 1], return_index=True)
    try:
        interp = LinearNDInterpolator(ab[first], h_[first])
    except QhullError as e:
        raise CropGeometryError("surface points are collinear or coincident in their own plane") from e
    Hh = interp(AA, BB)
    dist, _ = cKDTree(ab).query(np.stack([AA.ravel(), BB.ravel()], 1), k=1)
    Hh[(dist.reshape(Hh.shape) > cut) | ~np.isfinite(Hh)] = np.nan
    valid = np.isfinite(Hh)
    hs = smooth_nan(Hh, smooth_sigma)
    valid &= np.isfinite(hs)
    z0 = np.where(valid, hs, 0.0)
    ha = np.gradient(z0, step, axis=0)
    hb = np.gradient(z0, step, axis=1)
    n = n0[None, None, :] - ha[..., None] * e1[None, None, :] - hb[..., None] * e2[None, None, :]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    pos = c0[None, None, :] + AA[..., None] * e1[None, None, :] + BB[..., None] * e2[None, None, :] + hs[..., None] * n0[None, None, :]
    pos = pos + float(shift) * n
    if want is not None and not want(valid, pos, n):
        return None
    hh, ww = valid.shape
    slab = np.zeros((n_planes, hh, ww), np.uint8)
    loc = pos[valid] - np.asarray(origin, np.float64)
    nv = n[valid]
    KS = (np.arange(n_planes) - (n_planes - 1) / 2.0) * step
    for q, t in enumerate(KS):
        c = loc + t * nv
        val = map_coordinates(vol, [c[:, 0], c[:, 1], c[:, 2]], order=1, mode="constant", cval=0.0, prefilter=False)
        tmp = np.zeros(hh * ww, np.uint8)
        tmp[valid.ravel()] = np.clip(np.rint(val), 0, 255).astype(np.uint8)
        slab[q] = tmp.reshape(hh, ww)
    return dict(slab=slab, pos=np.where(valid[..., None], pos, np.nan), nrm=np.where(valid[..., None], n, np.nan),
                valid=valid, tilt_deg=float(np.degrees(np.arccos(np.clip(n0 @ r, -1, 1)))),
                plane_rms=float(np.sqrt(max(wv[0], 0) / len(pts))))


def paint(pos, nrm, prob, valid, lo, shape):
    """Each valid pixel writes prob at its voxel and +-1 voxel along its normal. Returns flat index, value."""
    m = valid & np.isfinite(prob)
    P, N, v = pos[m], nrm[m], prob[m].astype(np.float32)
    ii, vv = [], []
    for t in (-1.0, 0.0, 1.0):
        q = np.rint(P + t * N).astype(np.int64) - lo
        ok = ((q >= 0) & (q < np.asarray(shape))).all(1)
        ii.append((q[ok, 0] * shape[1] + q[ok, 1]) * shape[2] + q[ok, 2])
        vv.append(v[ok])
    return np.concatenate(ii), np.concatenate(vv)


def paint_steps(half_width):
    """Offsets along the normal, in voxels, at which paint_closest offers a pixel's value."""
    return np.arange(-int(round(2 * half_width)), int(round(2 * half_width)) + 1) * 0.5


def paints_into(pos, nrm, mask, box, half_width):
    """Pixels of mask that reach at least one voxel of box = (lo, hi), crop-local zyx, or the voxels next to it, which fill_gaps
    looks at, with the painting's own rounding."""
    lo, hi = np.asarray(box[0]) - 1, np.asarray(box[1]) + 1
    need = np.zeros(mask.shape, bool)
    p, n = pos[mask].astype(np.float64), nrm[mask].astype(np.float64)
    ok = np.zeros(len(p), bool)
    for t in paint_steps(half_width):  # for half_width 1 this includes the three steps of paint
        q = np.rint(p + t * n)
        ok |= ((q >= lo) & (q < hi)).all(1)
    need[mask] = ok
    return need


def fill_gaps(ink):
    """Surface pixels lie 1.025 voxels apart, so the painting steps over single voxels, sometimes a whole row of them. An unpainted
    voxel with a painted one on both sides, along any axis, gets the mean of those neighbours. Changes ink in place."""
    m = np.isfinite(ink)
    total, count = np.zeros(ink.shape, np.float32), np.zeros(ink.shape, np.uint8)
    for ax in range(3):
        a, b, t, c = (np.moveaxis(v, ax, 0) for v in (ink, m, total, count))
        gap = ~b[1:-1] & b[:-2] & b[2:]
        t[1:-1][gap] += (a[:-2][gap] + a[2:][gap]) / 2
        c[1:-1][gap] += 1
    gap = count > 0
    ink[gap] = total[gap] / count[gap]
    return ink


def paint_closest(items, half_width, n, box=None):
    """Thicker ink. Each valid pixel is offered to every voxel within half_width along its normal (half-voxel steps).
    A voxel reached by several surface pixels takes the value of the closest one, so a neighbouring sheet cannot
    overwrite a sheet that lies nearer; among equally close pixels the highest value counts. Voxels the pixels step over are filled
    (fill_gaps). Returns (n, n, n) float32, NaN = unpainted.
    box = (lo, hi): only the voxels inside it are painted, with the same values."""
    if not 1.0 <= float(half_width) <= 6.0:
        raise ValueError(f"painting.half_width must be between 1 and 6 voxels, not {half_width}")
    steps = paint_steps(half_width)
    lo, hi = (np.zeros(3), np.full(3, n)) if box is None else (np.maximum(np.asarray(box[0]) - 1, 0), np.minimum(np.asarray(box[1]) + 1, n))
    best = np.full(n ** 3, np.inf, np.float32)
    out = np.full(n ** 3, -1.0, np.float32)
    fields = []
    for it in items:
        m = it["valid"] & np.isfinite(it["prob"])
        fields.append((it["pos"][m].astype(np.float64), it["nrm"][m].astype(np.float64), it["prob"][m].astype(np.float32)))

    def reach(P, N, t):
        q = P + t * N
        r = np.rint(q).astype(np.int64)
        ok = ((r >= lo) & (r < hi)).all(1)
        return (r[ok, 0] * n + r[ok, 1]) * n + r[ok, 2], np.linalg.norm(r[ok] - P[ok], axis=1).astype(np.float32), ok

    for P, N, _ in fields:
        for t in steps:
            i, d, _ok = reach(P, N, t)
            np.minimum.at(best, i, d)
    for P, N, v in fields:
        for t in steps:
            i, d, ok = reach(P, N, t)
            w = d == best[i]
            np.maximum.at(out, i[w], v[ok][w])
    out[~np.isfinite(best)] = np.nan
    out = fill_gaps(out.reshape(n, n, n))
    if box is not None:  # the layer around the box was only painted for fill_gaps
        inside = tuple(slice(max(int(a), 0), max(int(b), 0)) for a, b in zip(*box))
        kept = out[inside].copy()
        out[:] = np.nan
        out[inside] = kept
    return out


def reduce_max(idx, val):
    if not len(idx):
        return idx, val
    u, inv = np.unique(idx, return_inverse=True)
    out = np.full(len(u), -1.0, np.float32)
    np.maximum.at(out, inv, val)
    return u, out
