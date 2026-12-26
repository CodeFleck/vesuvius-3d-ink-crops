"""Surface variants `axis` (the setting in config.json), `tilt` and `tiltweak`: the depth axis follows the crop's own sheet normal.

1. Estimate the dominant sheet normal from the structure tensor of the lightly smoothed sheet probability.
2. Build the frame with r := that normal (sign so n . r_centre >= 0), u := z projected perpendicular to n, v := r x u.
3. Run the unchanged resample / extract_surfaces (optionally the weak pass) in that frame."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.special import expit

from . import surfaces as S
from . import surfaces_weak as W
from .errors import CropGeometryError

THR_VOX = 0.3
SIGMA = 1.0
EDGE = 2


def sheet_axis(P_prob, r_centre, thr=THR_VOX, sigma=SIGMA, edge=EDGE):
    """Dominant sheet normal of a crop from the structure tensor of its sheet probability."""
    r = np.asarray(r_centre, np.float64)
    pr = np.asarray(P_prob, np.float32)
    p = ndimage.gaussian_filter(pr, sigma, mode="nearest")
    g = np.stack([ndimage.gaussian_filter(pr, sigma, order=tuple(1 if a == k else 0 for a in range(3)), mode="nearest")
                  for k in range(3)], -1).astype(np.float64)
    m = p >= thr
    if edge:
        m[:edge] = m[-edge:] = False
        m[:, :edge] = m[:, -edge:] = False
        m[:, :, :edge] = m[:, :, -edge:] = False
    gv = g[m]
    w = np.linalg.norm(gv, axis=1)
    keep = w > 1e-7
    gv, w = gv[keep], w[keep]
    if len(gv) < 20:
        return dict(n=r.copy(), angle_deg=0.0, lam=[0.0, 0.0, 0.0], planarity=float("nan"), ratio=float("nan"),
                    n_vox=int(len(gv)), ok=False)
    J = (gv * w[:, None]).T @ gv
    lam, V = np.linalg.eigh(J)
    n = V[:, 2].copy()
    if float(n @ r) < 0:
        n = -n
    n /= np.linalg.norm(n)
    ang = float(np.degrees(np.arccos(np.clip(n @ r, -1, 1))))
    lam = [float(x) for x in lam[::-1]]
    return dict(n=n, angle_deg=ang, lam=lam, planarity=float(lam[0] / max(sum(lam), 1e-30)),
                ratio=float(lam[1] / max(lam[0], 1e-30)), n_vox=int(len(gv)), ok=True)


def clamp_axis(n, r_centre, max_angle):
    """Rotate n toward r_centre so their angle is at most max_angle degrees (None = no clamp)."""
    if max_angle is None:
        return n
    c = float(np.clip(n @ r_centre, -1, 1))
    a = np.degrees(np.arccos(c))
    if a <= max_angle:
        return n
    e = n - c * r_centre
    e /= np.linalg.norm(e)
    t = np.radians(max_angle)
    return np.cos(t) * r_centre + np.sin(t) * e


def frame_tilt(n, cube=S.DEFAULT_CUBE, origin_zyx=None):
    """Frame dict (centre, r, u, v) with r := n, u nearest +z perpendicular to n, v := r x u."""
    origin_zyx = np.zeros(3) if origin_zyx is None else origin_zyx
    c = np.asarray(origin_zyx, np.float64) + (cube - 1) / 2.0
    r = np.asarray(n, np.float64)
    if abs(np.linalg.norm(r) - 1.0) > 1e-12:
        r = r / np.linalg.norm(r)
    ez = np.array([1.0, 0.0, 0.0])
    u = ez - float(ez @ r) * r
    nu_ = np.linalg.norm(u)
    if nu_ < 1e-6:
        u = np.array([0.0, 1.0, 0.0]) - r[1] * r
        nu_ = np.linalg.norm(u)
    u = u / nu_
    u = u - float(u @ r) * r      # second Gram-Schmidt pass: r within ~1e-4 rad of z failed the assert below
    u = u / np.linalg.norm(u)
    v = np.cross(r, u)
    v /= np.linalg.norm(v)
    if not (abs(np.dot(u, v)) < 1e-12 and abs(np.dot(u, r)) < 1e-12 and np.allclose(np.cross(u, v), r)):
        raise CropGeometryError(f"no orthonormal frame for sheet normal {r.tolist()}")
    return dict(centre=c, r=r, u=u, v=v)


def grids_for(fr, cube=S.DEFAULT_CUBE, du=2, dv=2, dd=1):
    """Grids of surfaces.grids, widened where the tilted axes need it."""
    u0, v0, d0 = S.grids(cube, du, dv, dd)
    half = (cube - 1) / 2.0
    nu = max(len(u0), 2 * int(np.ceil(half * np.abs(fr["u"]).sum() / du)) + 1)
    nv = max(len(v0), 2 * int(np.ceil(half * np.abs(fr["v"]).sum() / dv)) + 1)
    nd = max(len(d0), 2 * int(np.ceil(half * np.abs(fr["r"]).sum() / dd)) + 1)
    u = (np.arange(nu) - (nu - 1) / 2.0) * du
    v = (np.arange(nv) - (nv - 1) / 2.0) * dv
    d = (np.arange(nd) - (nd - 1) / 2.0) * dd
    return u.astype(np.float32), v.astype(np.float32), d.astype(np.float32)


def tilted_P(dense, n_cube, centre_yx, force_axis=None, max_angle=None, r_ref=None):
    """Probability resampled in the tilted frame. Returns (P, fr, u, v, d, axis_info)."""
    fr0 = S.frame(np.zeros(3), cube=n_cube, centre_yx=tuple(float(v) for v in centre_yx))
    if r_ref is not None:  # 'axis' variant: this direction replaces the horizontal centre direction
        r_ref = np.asarray(r_ref, np.float64)
        fr0 = dict(fr0, r=r_ref / np.linalg.norm(r_ref))
    prob = expit(np.asarray(dense["sheet"], np.float32))
    ax = sheet_axis(prob, fr0["r"])
    if force_axis is not None:
        nn = np.asarray(force_axis, np.float64)
        ax = dict(ax, n=nn, angle_deg=float(np.degrees(np.arccos(np.clip(nn @ fr0["r"], -1, 1)))), forced=True)
    else:
        ax["n"] = clamp_axis(ax["n"], fr0["r"], max_angle)
        ax["angle_deg"] = float(np.degrees(np.arccos(np.clip(ax["n"] @ fr0["r"], -1, 1))))
    fr = frame_tilt(ax["n"], cube=n_cube)
    assert float(fr["r"] @ fr0["r"]) >= -1e-12
    u, v, d = grids_for(fr, cube=n_cube)
    P = S.resample(prob, np.zeros(3, np.int32), fr, u, v, d, stride=int(dense["stride"]))
    return P, fr, u, v, d, ax


def stage_a_surfaces_tilt(dense, n, centre_yx, cfg=None, weak=False, face_orient=False, log=print, force_axis=None, r_ref=None):
    """Base stage A in the tilted frame. Same output format; info gains the axis estimate."""
    sc = (cfg or {}).get("surfaces", {})
    P, fr, u, v, d, ax = tilted_P(dense, n, centre_yx, force_axis=force_axis, max_angle=sc.get("max_angle"),
                                    r_ref=r_ref)
    if weak:
        sfs, info = W.extract_surfaces_weak(P, thr=float(sc.get("thr", S.THR)), thr_weak=float(sc.get("thr_weak", W.THR_WEAK)),
                                            max_jump=float(sc.get("max_jump", S.MAX_JUMP)),
                                            min_frac=float(sc.get("min_frac", S.MIN_FRAC)),
                                            min_cols=int(sc.get("min_cols", S.MIN_COLS)),
                                            min_attach=int(sc.get("min_attach", W.MIN_ATTACH)))
    else:
        sfs, info = S.extract_surfaces(P, thr=float(sc.get("thr", S.THR)), max_jump=float(sc.get("max_jump", S.MAX_JUMP)),
                                       min_frac=float(sc.get("min_frac", S.MIN_FRAC)), min_cols=int(sc.get("min_cols", S.MIN_COLS)))
    out = []
    for sf in sfs:
        pts = S.surface_points_zyx(sf["d"], fr, u, v)
        fc = None
        if dense.get("face") is not None and len(pts):
            fp = S.sample_dense(dense["face"], pts + 1.5 * fr["r"][None, :], int(dense["stride"]))
            fm = S.sample_dense(dense["face"], pts - 1.5 * fr["r"][None, :], int(dense["stride"]))
            ok = np.isfinite(fp) & np.isfinite(fm)
            if ok.sum() >= 10:
                fc = float(np.mean(expit(fp[ok])) - np.mean(expit(fm[ok])))
        e = dict(pts=pts, n_columns=int(sf["n_columns"]), mean_p=float(sf["mean_p"]), frac=float(sf["frac"]),
                 dominant=bool(sf["dominant"]), face_cos=fc)
        if weak:
            a, b = np.nonzero(np.isfinite(sf["d"]))
            e["weak"] = bool(sf["weak"])
            e["p"] = sf["p"][a, b] if "p" in sf else None
        out.append(e)
    info = dict(info, axis=[float(x) for x in ax["n"]], axis_angle_deg=float(ax["angle_deg"]),
                planarity=ax.get("planarity"), ratio=ax.get("ratio"), axis_ok=bool(ax.get("ok", True)), axis_lam=ax.get("lam"))
    log(f"  A surfaces (tilt {ax['angle_deg']:.1f} deg, planarity {ax.get('planarity', float('nan')):.2f}): "
        f"{len(out)} extracted ({info['n_peaks']} peaks over {info['n_valid_columns']} valid columns)")
    return out, fr, info
