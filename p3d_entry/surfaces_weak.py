"""Optional surface variant: keep weak ridges attached to strong surfaces (off by default in config.json).

Pass 1 is the base extractor unchanged. Pass 2 finds peaks down to thr_weak, removes peaks already
used by pass-1 surfaces, grows regions with the same rule, and keeps a weak region only when at
least min_attach of its columns touch a pass-1 surface within max_jump in depth."""
from __future__ import annotations

import collections

import numpy as np
from scipy.special import expit

from . import surfaces as S

THR, THR_WEAK, MAX_JUMP, MIN_COLS, MIN_ATTACH = S.THR, 0.15, S.MAX_JUMP, S.MIN_COLS, 5


def grow(peaks, nu, nv, max_jump=MAX_JUMP, min_cols=MIN_COLS, min_frac=S.MIN_FRAC, n_valid=1):
    """Greedy region growing on a given peaks list. Returns (regions, n_small)."""
    seeds = sorted(((pv, j, t) for j, pk in enumerate(peaks) for t, (dd, pv) in enumerate(pk)), key=lambda s: -s[0])
    used = [set() for _ in range(nu * nv)]
    out, n_small = [], 0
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
            n_small += 1
            continue
        h = np.full((nu, nv), np.nan, np.float32)
        pm = np.full((nu, nv), np.nan, np.float32)
        for jj, (dd, pp) in col.items():
            a, b = divmod(jj, nv)
            h[a, b] = dd
            pm[a, b] = pp
        frac = len(col) / max(1, n_valid)
        out.append(dict(d=h, p=pm, n_columns=len(col), mean_p=float(np.mean([pp for _dd, pp in col.values()])),
                        frac=frac, dominant=bool(frac >= min_frac)))
    out.sort(key=lambda s: -s["mean_p"])
    return out, n_small


def attached_columns(h, H1, max_jump=MAX_JUMP):
    """Columns of h with a 4-neighbour column where a pass-1 surface lies within max_jump in depth."""
    if H1.shape[0] == 0:
        return 0
    nu, nv = h.shape
    a, b = np.nonzero(np.isfinite(h))
    d = h[a, b]
    ok = np.zeros(len(a), bool)
    for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        aa, bb = a + da, b + db
        inb = (aa >= 0) & (aa < nu) & (bb >= 0) & (bb < nv)
        hit = np.zeros(len(a), bool)
        if inb.any():
            nbh = H1[:, aa[inb], bb[inb]]
            hit[inb] = (np.abs(nbh - d[inb][None, :]) <= max_jump).any(0)
        ok |= hit
    return int(ok.sum())


def extract_surfaces_weak(P, thr=THR, thr_weak=THR_WEAK, max_jump=MAX_JUMP, min_frac=S.MIN_FRAC,
                          min_cols=MIN_COLS, min_attach=MIN_ATTACH):
    """Returns (surfaces, info). Pass 1 is surfaces.extract_surfaces unchanged (weak=False)."""
    nu, nv, nd = P.shape
    s1, info = S.extract_surfaces(P, thr=thr, max_jump=max_jump, min_frac=min_frac, min_cols=min_cols)
    out = []
    for s in s1:
        s = dict(s)
        s["weak"] = False
        out.append(s)
    info = dict(info, kept_pass1=len(s1), weak_kept=0, weak_dropped_small=0, weak_dropped_unattached=0, n_peaks_weak=0)
    if thr_weak is None or thr_weak >= thr:
        return out, info
    peaks, n_pk = S.column_maxima(P, thr_weak)
    info["n_peaks_weak"] = n_pk
    if not n_pk:
        return out, info
    H1 = np.stack([s["d"] for s in s1]) if s1 else np.zeros((0, nu, nv), np.float32)
    if len(s1):
        flat = H1.reshape(len(s1), nu * nv)
        for j in range(nu * nv):
            if not peaks[j]:
                continue
            hs = flat[:, j]
            hs = hs[np.isfinite(hs)]
            if hs.size:
                peaks[j] = [(dd, pv) for (dd, pv) in peaks[j] if np.abs(hs - dd).min() > 1.0]
    valid = np.isfinite(P).any(2).ravel()
    n_valid = int(valid.sum())
    regs, n_small = grow(peaks, nu, nv, max_jump, min_cols, min_frac, n_valid)
    info["weak_dropped_small"] = n_small
    for r in regs:
        na = attached_columns(r["d"], H1, max_jump)
        if na < min_attach:
            info["weak_dropped_unattached"] += 1
            continue
        r["weak"] = True
        r["n_attach"] = na
        out.append(r)
        info["weak_kept"] += 1
    return out, info


def stage_a_surfaces_weak(dense, n, centre_yx, cfg=None, face_orient=False, log=print):
    """Base stage A with the weak pass appended. Same output format plus weak (bool) and p (peak values)."""
    sc = (cfg or {}).get("surfaces", {})
    fr = S.frame(np.zeros(3), cube=n, centre_yx=tuple(float(v) for v in centre_yx))
    u, v, d = S.grids(cube=n)
    P = S.resample(expit(np.asarray(dense["sheet"], np.float32)), np.zeros(3, np.int32), fr, u, v, d,
                   stride=int(dense["stride"]))
    sfs, info = extract_surfaces_weak(P, thr=float(sc.get("thr", THR)), thr_weak=float(sc.get("thr_weak", THR_WEAK)),
                                      max_jump=float(sc.get("max_jump", MAX_JUMP)), min_frac=float(sc.get("min_frac", S.MIN_FRAC)),
                                      min_cols=int(sc.get("min_cols", MIN_COLS)), min_attach=int(sc.get("min_attach", MIN_ATTACH)))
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
        a, b = np.nonzero(np.isfinite(sf["d"]))
        out.append(dict(pts=pts, n_columns=int(sf["n_columns"]), mean_p=float(sf["mean_p"]), frac=float(sf["frac"]),
                        dominant=bool(sf["dominant"]), face_cos=fc, weak=bool(sf["weak"]),
                        p=(sf["p"][a, b] if "p" in sf else None)))
    log(f"  A surfaces: {len(out)} ({info['kept_pass1']} strong + {info['weak_kept']} weak; weak dropped "
        f"{info['weak_dropped_unattached']} unattached, {info['weak_dropped_small']} small)")
    return out, fr, info
