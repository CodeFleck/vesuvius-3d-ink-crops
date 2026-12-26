"""One crop, start to end: raw crop + scroll centre -> ink volume on the crop's own grid.

Stages:
  A surfaces: page-finder dense sheet output -> surfaces (base, or an optional variant from config.json); with
     surfaces.complete the pieces of a sheet are joined and the sheet is continued over the crop (surfaces_complete.py)
  B slabs/reader: each surface's 21-plane slab from the crop's own voxels -> reader -> probability map
  C ink: each surface pixel paints its probability along its normal, painting.half_width voxels to each side; where two
     sheets reach the same voxel the closer one counts (half_width 1: the thin painting, max over pieces)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import meshfree as M
from . import written_side as WS
from . import surfaces as S
from . import surfaces_complete as SC
from .errors import CropGeometryError


def peak_mb():
    """Peak working set of this process in MB (Windows) or ru_maxrss (POSIX); None when neither works."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32")
        ps = ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        try:
            import resource
            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        except Exception:  # noqa: BLE001
            return None


def load_dense(path, n, stride_default=2):
    """Load a dense npz written for this crop. -> dict(sheet, face or None, stride)."""
    z = np.load(path)
    if "sheet" not in z.files:
        raise ValueError(f"{path}: no `sheet` key (keys {z.files})")
    stride = int(z["stride"]) if "stride" in z.files else int(stride_default)
    sheet = z["sheet"].astype(np.float32)
    face = z["face"].astype(np.float32) if "face" in z.files else None
    want = int(np.ceil(n / stride))
    if sheet.shape != (want, want, want):
        raise ValueError(f"{path}: sheet shape {sheet.shape} does not cover a {n}^3 crop at stride {stride} "
                         f"(expected {(want, want, want)})")
    if "origin_zyx" in z.files and np.any(np.asarray(z["origin_zyx"]) != 0):
        raise ValueError(f"{path}: origin_zyx {np.asarray(z['origin_zyx']).tolist()} is not crop-local ([0,0,0])")
    return dict(sheet=sheet, face=face, stride=stride)


def _clean(sfs):
    for s_ in sfs:
        s_["pts"] = np.asarray(s_["pts"])[np.isfinite(s_["pts"]).all(1)]
    return [s_ for s_ in sfs if len(s_["pts"]) >= 10]


def stage_a(dense, n, centre_yx, cfg, face_orient=False, log=print, r_axis=None):
    """Dispatch the surface step according to surfaces.variant in config.json."""
    sc = cfg.get("surfaces", {})
    variant = str(sc.get("variant", "base")).lower()
    if variant == "base":
        return S.stage_a_surfaces(dense, n, centre_yx, cfg=cfg, face_orient=face_orient, log=log)
    if variant == "weak":
        from . import surfaces_weak as SW
        sfs, fr, info = SW.stage_a_surfaces_weak(dense, n, centre_yx, cfg=cfg, face_orient=face_orient, log=log)
        return _clean(sfs), fr, info
    if variant in ("tilt", "tiltweak"):
        from . import surfaces_tilt as ST
        sfs, fr, info = ST.stage_a_surfaces_tilt(dense, n, centre_yx, cfg=cfg, weak=(variant == "tiltweak"),
                                                 face_orient=face_orient, log=log)
        return _clean(sfs), fr, info
    if variant == "axis":
        if r_axis is None:
            raise ValueError("surfaces.variant 'axis' needs r_axis (Umbilicus.r_axis of the crop centre)")
        from . import surfaces_tilt as ST
        sfs, fr, info = ST.stage_a_surfaces_tilt(dense, n, centre_yx, cfg=cfg, face_orient=face_orient, log=log, r_ref=r_axis)
        return _clean(sfs), fr, dict(info, r_axis=[float(v) for v in r_axis])
    raise ValueError(f"unknown surfaces.variant {variant!r} (base | weak | tilt | tiltweak | axis)")


def stage_b(surfaces, fr, vol, n, cfg, reader, device="cpu", log=print, need_box=None):
    """Cut each surface's slab from the crop, read it, return the painting fields. need_box = (lo, hi) in crop voxels: the
    only part of the crop whose ink is used; surfaces that paint nothing there are left out."""
    sc = cfg.get("slab", {})
    orient = M.parse_orient(cfg.get("orientation", "u,-v"))
    cut = float(sc.get("cut", 3.5))
    min_px = int(sc.get("min_px", 64))
    step = float(sc.get("step_voxels", M.STEP))
    half_width = painting_half_width(cfg)
    items = []
    skipped = elsewhere = 0
    why = []

    def want(valid, pos, nrm):
        """Known before the planes are cut: is the surface large enough, and does it paint into need_box?"""
        aa = np.nonzero(valid.any(1))[0]
        bb = np.nonzero(valid.any(0))[0]
        if len(aa) == 0 or min(aa[-1] - aa[0] + 1, bb[-1] - bb[0] + 1) < min_px:
            why.append("small")
            return False
        if need_box is not None and not M.paints_into(pos, nrm, valid, need_box, half_width).any():
            why.append("elsewhere")
            return False
        return True

    t_slab = t_read = 0.0
    for s in surfaces:
        t0 = time.perf_counter()
        try:
            sd = SC.slab_from_sheet(s, vol, step, int(sc.get("n_planes", M.NPL)), want) if "pos" in s else \
                M.slab_from_points(s["pts"], fr["r"], vol, np.zeros(3), 0.0, cut=cut, step=step,
                                   n_planes=int(sc.get("n_planes", M.NPL)), smooth_sigma=float(sc.get("smooth_sigma", M.SMOOTH_SIGMA)), want=want)
        except CropGeometryError as e:  # only slivers far below min_px get here: leave out this piece, keep the crop's other pages
            log(f"  one surface left out: {e}")
            skipped += 1
            continue
        if sd is None:
            small = why.pop() == "small"
            skipped += small
            elsewhere += not small
            t_slab += time.perf_counter() - t0
            continue
        sl, pos, nrm, vd = sd["slab"], sd["pos"], sd["nrm"], sd["valid"]
        aa = np.nonzero(vd.any(1))[0]
        bb = np.nonzero(vd.any(0))[0]
        size = min(aa[-1] - aa[0] + 1, bb[-1] - bb[0] + 1)
        vd = vd & (sl.max(0) > 0)
        sl_o = M.orient_img(sl, orient, 1)
        pos_o = M.orient_img(pos, orient, 0)
        nrm_o = M.orient_img(nrm, orient, 0)
        vd_o = M.orient_img(vd, orient, 0)
        t_slab += time.perf_counter() - t0
        t0 = time.perf_counter()
        aa = np.nonzero(vd_o.any(1))[0]
        bb = np.nonzero(vd_o.any(0))[0]
        prob_o = np.full(vd_o.shape, np.nan, np.float32)
        if len(aa) and len(bb):
            part = (slice(aa[0], aa[-1] + 1), slice(bb[0], bb[-1] + 1))
            box = np.ascontiguousarray(sl_o[(slice(None),) + part])
            if need_box is not None and getattr(reader, "takes_need", False):
                prob_o[part] = reader.predict(box, M.paints_into(pos_o[part], nrm_o[part], vd_o[part], need_box, half_width))
            else:
                prob_o[part] = reader.predict(box)
            if min(box.shape[1:]) >= 34 and not np.isfinite(prob_o[part]).all():  # below 34 pixels the reader gives no answer
                raise CropGeometryError("the reader gave values that are not finite numbers")
        t_read += time.perf_counter() - t0
        items.append(dict(pos=pos_o, nrm=nrm_o, prob=prob_o, valid=vd_o, size=int(size), n_columns=s["n_columns"],
                          mean_p=s["mean_p"], face_cos=s["face_cos"], tilt_deg=float(sd["tilt_deg"]),
                          plane_rms=float(sd["plane_rms"])))
    log(f"  B slabs {t_slab:.1f}s, reader {t_read:.1f}s; {len(items)} read, {skipped} skipped (< {min_px} px)"
        + (f", {elsewhere} outside this block" if elsewhere else ""))
    return items, dict(t_slab=round(t_slab, 2), t_read=round(t_read, 2), n_read=len(items), n_skipped=int(skipped))


def join_and_complete(surfaces, dense, n, centre_yx, cfg, r, log=print):
    """surfaces.complete: the crop's pieces as whole sheets. Pieces are kept as they are where the method does not apply (the
    scroll centre lies in the crop) or finds no depth function. -> (surfaces, info)"""
    t0 = time.perf_counter()
    if n % SC.CELL or int(dense["stride"]) != SC.STRIDE:
        raise ValueError(f"surfaces.complete needs a crop edge that is a multiple of {SC.CELL} and a dense output of stride {SC.STRIDE}")
    why = None
    if SC.holds_centre(centre_yx, n):
        why = "the scroll centre lies in this crop"
    else:
        try:
            sheets = SC.complete_sheets(surfaces, dense["sheet"], r, float(cfg.get("slab", {}).get("step_voxels", M.STEP)))
        except CropGeometryError as e:
            why = str(e)
    t = round(time.perf_counter() - t0, 2)
    if why is not None:
        log(f"  A pieces not joined: {why}")
        return surfaces, dict(t=t, sheets=None, not_joined=why)
    log(f"  A {len(surfaces)} pieces joined to {len(sheets)} sheets, {t:.1f}s")
    return sheets, dict(t=t, sheets=len(sheets))


def painting_half_width(cfg):
    """painting.half_width from config.json (1.0 if there is no painting block); anything but a number from 1 to 6 is refused."""
    pc = cfg.get("painting", {})
    v = pc.get("half_width", 1.0) if isinstance(pc, dict) and not set(pc) - {"half_width"} else None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 1.0 <= v <= 6.0:
        raise ValueError(f'config.json: "painting" must be {{"half_width": number from 1 to 6}}, not {pc!r}')
    return float(v)


def stage_c(items, n, half_width=1.0, need_box=None):
    """Paint the surfaces' ink into the crop. half_width 1: each pixel at its voxel and +-1 along its normal, max inside the
    crop. Above 1: meshfree.paint_closest (thicker ink, the closest sheet wins a contested voxel)."""
    t0 = time.perf_counter()
    if float(half_width) != 1.0:
        ink = M.paint_closest(items, half_width, n, box=need_box).astype(np.float16)
        return ink, dict(t_paint=round(time.perf_counter() - t0, 2), n_painted=int(np.isfinite(ink).sum()))
    lo = np.zeros(3, np.int64)
    shp = (n, n, n)
    idx, val = [], []
    for it in items:
        i_, v_ = M.paint(it["pos"], it["nrm"], it["prob"], it["valid"], lo, shp)
        if len(i_):
            idx.append(i_)
            val.append(v_)
    flat = np.full(n ** 3, np.nan, np.float32)
    if idx:
        u, v = M.reduce_max(np.concatenate(idx), np.concatenate(val).astype(np.float32))
        flat[u] = v
    ink = flat.reshape(shp).astype(np.float16)
    t = round(time.perf_counter() - t0, 2)
    return ink, dict(t_paint=t, n_painted=int(np.isfinite(ink).sum()))


class _Slabs:
    """In the reader's place: keeps the planes instead of reading them."""

    def __init__(self):
        self.slabs = []

    def predict(self, slab21):
        self.slabs.append(slab21)
        return np.zeros(slab21.shape[1:], np.float32)


def infer_crop(crop, centre_yx, cfg, dense=None, reader=None, pagefinder=None, device="cpu",
               out=None, face_orient=False, log=print, r_axis=None, need_box=None, axis_dir=None):
    """Run the three stages on one crop.

    ``need_box`` = (lo, hi), crop-local voxels: the caller uses the ink inside it only. Inside it the ink is exactly what it
    is without need_box; outside it may be missing.

    ``dense`` may be a dict (sheet/face/stride), a path to a dense npz, or None (then
    ``pagefinder.predict(crop)`` is run). ``reader`` is a SlabReader; None builds the configured one.
    Returns dict(ink=float16 array, surfaces=..., info=...). When ``out`` is given, writes
    ink.npy, surfaces.npz and run.json there."""
    t_all = time.perf_counter()
    crop = np.asarray(crop)
    if crop.dtype != np.uint8:
        log(f"  note: crop dtype {crop.dtype} != uint8; the reader expects the scan's native uint8 values")
    if crop.ndim != 3 or len(set(crop.shape)) != 1:
        raise ValueError(f"crop shape {crop.shape}: a cubic (n,n,n) uint8 array in zyx is required")
    n = int(crop.shape[0])
    complete = SC.completes_sheets(cfg, n)  # refuse a wrong setting or crop size before the page-finder runs
    vol = np.ascontiguousarray(crop)
    timings = {}
    if isinstance(dense, (str, Path)):
        dense = load_dense(dense, n, stride_default=int(cfg.get("dense_stride", 2)))
    if dense is None:
        if pagefinder is None:
            raise ValueError("no dense page-finder output and no pagefinder given")
        t0 = time.perf_counter()
        dense = pagefinder.predict(vol)
        dense["stride"] = int(cfg.get("dense_stride", 2))
        if not np.isfinite(dense["sheet"]).all():
            raise CropGeometryError("the page-finder gave values that are not finite numbers")
        timings["P_pagefinder"] = round(time.perf_counter() - t0, 2)
    dense = dict(dense)
    dense.setdefault("stride", int(cfg.get("dense_stride", 2)))
    t0 = time.perf_counter()
    surfaces, fr, ainfo = stage_a(dense, n, centre_yx, cfg, face_orient=face_orient, log=log, r_axis=r_axis)
    timings["A_surfaces"] = round(time.perf_counter() - t0, 2)
    n_extracted, joined = len(surfaces), {}
    if complete and surfaces:
        surfaces, joined = join_and_complete(surfaces, dense, n, centre_yx, cfg, fr["r"] if r_axis is None else r_axis, log=log)
        timings["A_complete"] = joined.pop("t")
        max_cos = float(cfg.get("surfaces", {}).get("fibre_side_max_cos", 0.0))
        if max_cos > 0 and axis_dir is not None and r_axis is not None and surfaces and "not_joined" not in joined:
            t0 = time.perf_counter()
            rec = _Slabs()
            seen, _ = stage_b(surfaces, fr, vol, n, cfg, rec, log=lambda *a: None)
            try:
                turn, side = WS.upside_down(seen, rec.slabs, axis_dir, r_axis, max_cos, float(cfg["surfaces"].get("fibre_side_min_vote", 0.0)))
            except (ValueError, FloatingPointError, IndexError, np.linalg.LinAlgError) as e:  # keep the side the centre gives
                turn, side = False, dict(fibre_vote=None, side_error=repr(e))
            if turn:  # the same surface step with the opposite "written side" direction
                r_axis = -np.asarray(r_axis, float)
                surfaces, fr, ainfo = stage_a(dense, n, centre_yx, cfg, face_orient=face_orient, log=log, r_axis=r_axis)
                surfaces, again = join_and_complete(surfaces, dense, n, centre_yx, cfg, r_axis, log=log)
                again.pop("t")
                joined.update(again)
            joined.update(side, turned=turn)
            timings["A_side"] = round(time.perf_counter() - t0, 2)
            log(f"  A side: {side}, turned {turn}")
    if reader is None:
        from .reader import make_reader
        t0 = time.perf_counter()
        reader = make_reader(cfg, device=device)
        timings["B_load_reader"] = round(time.perf_counter() - t0, 2)
    if not surfaces:
        items, bmeta = [], dict(t_slab=0.0, t_read=0.0, n_read=0, n_skipped=0)
    else:
        items, bmeta = stage_b(surfaces, fr, vol, n, cfg, reader, device=device, log=log, need_box=need_box)
    timings["B_slabs"] = bmeta["t_slab"]
    timings["B_reader"] = bmeta["t_read"]
    ink, cmeta = stage_c(items, n, painting_half_width(cfg), need_box=need_box)
    timings["C_paint"] = cmeta["t_paint"]
    timings["total"] = round(time.perf_counter() - t_all, 2)
    log(f"  C paint: {cmeta['n_painted']} painted voxels of {n ** 3} ({100.0 * cmeta['n_painted'] / n ** 3:.2f}%)")
    # surfaces.npz payload
    if items:
        pos = np.concatenate([it["pos"][it["valid"]] for it in items]).astype(np.float32)
        sid = np.concatenate([np.full(int(it["valid"].sum()), i, np.int32) for i, it in enumerate(items)])
        nrm = np.concatenate([it["nrm"][it["valid"]] for it in items]).astype(np.float32)
        tab = dict(n_columns=[it["n_columns"] for it in items], mean_p=[it["mean_p"] for it in items],
                   size_px=[it["size"] for it in items], tilt_deg=[it["tilt_deg"] for it in items],
                   plane_rms=[it["plane_rms"] for it in items],
                   face_cos=[np.nan if it["face_cos"] is None else it["face_cos"] for it in items],
                   n_points=[int(it["valid"].sum()) for it in items])
    else:
        pos = np.zeros((0, 3), np.float32)
        sid = np.zeros(0, np.int32)
        nrm = np.zeros((0, 3), np.float32)
        tab = dict(n_columns=[], mean_p=[], size_px=[], tilt_deg=[], plane_rms=[], face_cos=[], n_points=[])
    res = dict(what="3D ink prediction: raw crop -> ink volume on the crop's own grid",
               crop=dict(shape=list(crop.shape), dtype=str(crop.dtype), nonzero_voxels=int((crop != 0).sum())),
               centre_yx_crop_local=[float(v) for v in centre_yx], orientation=cfg.get("orientation", "u,-v"),
               surfaces_variant=str(cfg.get("surfaces", {}).get("variant", "base")),
               **({} if r_axis is None else dict(r_axis=[float(v) for v in r_axis])),
               dense=dict(stride=int(dense["stride"]), has_face=bool(dense.get("face") is not None)),
               counts=dict(n_surfaces_extracted=n_extracted, n_read=bmeta["n_read"], n_skipped=bmeta["n_skipped"],
                           n_painted_voxels=cmeta["n_painted"], n_points_surfaces=int(len(pos))),
               **(dict(surfaces_complete=joined) if joined else {}), timings_s=timings, peak_rss_mb=peak_mb(), device=device)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "ink.npy", ink)
        np.savez(out / "surfaces.npz", pos=pos, sid=sid, nrm=nrm, origin_zyx=np.zeros(3, np.int32),
                 **{k: np.asarray(v, np.float32) for k, v in tab.items()})
        with open(out / "run.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    log(f"  crop done: {res['counts']}; timings {timings}; peak RSS {res['peak_rss_mb']} MB")
    return dict(ink=ink, surfaces=pos, sid=sid, nrm=nrm, table=tab, info=res, items=items)
