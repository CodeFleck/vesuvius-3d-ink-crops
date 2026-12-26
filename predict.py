#!/usr/bin/env python3
"""3D ink prediction entry point.

  python predict.py pagefinder --config config.json --crop cube.npy --out dense.npz [--device cpu]
  python predict.py crop      --config config.json --crop cube.npy --centre-yx Y X --out OUTDIR [--dense dense.npz]
  python predict.py volume    --config config.json --zarr VOL.zarr --umbilicus umb.json --z0 Z0 --z1 Z1 --out OUT.zarr

World (z, y, x) order everywhere; volumes are uint8. All settings come from config.json; weight
paths in it may be relative to that file. ``--device cuda`` uses CUDA when available.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

# Before numpy is loaded: the surface step solves many thousand 3 x 3 systems, and OpenBLAS starting its threads for each of them
# makes that step several times slower. Always 1, whatever the shell has set: the depth function's solver rounds differently with
# another number, and ink voxels change. PyTorch's own threads are set by runtime.threads.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from p3d_entry.config import load_config, resolve_path  # noqa: E402


def _device(name):
    """The device to use: --device, else the GPU if PyTorch sees one."""
    import torch
    name = name or ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        print("!!! Running on the processor, not on a GPU: a crop takes minutes instead of seconds. For a GPU: --device cuda, and a PyTorch "
              "with CUDA (README.md, Install)", file=sys.stderr, flush=True)
    return name


def check_centre(umb, src, z0, z1):
    """Refuse a centre file that cannot belong to this scan, say so if it names another one."""
    scan = str(src.base if src.remote else src.root).replace("\\", "/")
    meta = umb.meta if isinstance(umb.meta, dict) else {}
    out = [z for z in range(z0, z1, 100) if not all(0 <= c < n for c, n in zip(umb.centre_yx(z), src.shape[1:]))]
    if out:
        raise SystemExit(f"umbilicus refused: at z {out[0]} its centre (y, x) = {tuple(round(c) for c in umb.centre_yx(out[0]))} lies outside "
                         f"the scan, which is {src.shape[1]} x {src.shape[2]}. It was probably made for another scan of this scroll"
                         + (f": it names {meta['volume']}" if meta.get("volume") else ""))
    ids = [re.findall(r"(?<![0-9])20[0-9]{12}(?![0-9])", str(s)) for s in (meta.get("volume", ""), scan)]
    if all(ids) and not set(ids[0]) & set(ids[1]):
        print(f"!!! The umbilicus file names another scan ({meta['volume']}) than the one given ({scan}). Its coordinates are used as they are: "
              "if the two scans differ in size or position, the output is wrong", file=sys.stderr, flush=True)
    if umb.z[-1] < z0 or umb.z[0] >= z1:
        print(f"!!! The umbilicus file has no point between z {z0} and {z1} (its points: {umb.z[0]:.0f} to {umb.z[-1]:.0f}). The nearest point "
              "is used", file=sys.stderr, flush=True)


def _runtime(cfg, device):
    import torch
    threads = int(cfg.get("runtime", {}).get("threads", 4))
    try:
        torch.set_num_threads(threads)
    except Exception:  # noqa: BLE001
        pass
    seed = int(cfg.get("runtime", {}).get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")


def cmd_pagefinder(a):
    from p3d_entry.pagefinder import PageFinder
    cfg = load_config(a.config)
    _runtime(cfg, a.device)
    pf = PageFinder(resolve_path(cfg, cfg["page_finder"]["body_checkpoint"]),
                    resolve_path(cfg, cfg["page_finder"]["head_checkpoint"]), device=a.device,
                    cube=int(cfg.get("cube", 192)), stride=int(cfg.get("dense_stride", 2)),
                    half=float(cfg.get("dense_half", 0.5)),
                    chunk=int(cfg["page_finder"].get("chunk_points", 200000)),
                    amp=str(cfg["page_finder"].get("amp", "auto")))
    raw = np.load(a.crop)
    out = pf.predict(raw)
    path = a.out
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, sheet=out["sheet"].astype(np.float16), face=out["face"].astype(np.float16),
             ink=out["ink"].astype(np.float16), stride=np.int32(cfg.get("dense_stride", 2)))
    print(f"pagefinder: {raw.shape} -> {out['sheet'].shape}, written {path}")


def cmd_crop(a):
    from p3d_entry.pipeline import infer_crop
    from p3d_entry.pagefinder import PageFinder
    from p3d_entry.reader import make_reader
    from p3d_entry.surfaces_complete import completes_sheets
    cfg = load_config(a.config)
    _runtime(cfg, a.device)
    raw = np.load(a.crop)
    completes_sheets(cfg, raw.shape[0])  # refuse a wrong setting or crop size before the models are loaded
    dense = a.dense
    pf = None
    if dense is None:
        pf = PageFinder(resolve_path(cfg, cfg["page_finder"]["body_checkpoint"]),
                        resolve_path(cfg, cfg["page_finder"]["head_checkpoint"]), device=a.device,
                        cube=int(cfg.get("cube", 192)), stride=int(cfg.get("dense_stride", 2)),
                        half=float(cfg.get("dense_half", 0.5)),
                        chunk=int(cfg["page_finder"].get("chunk_points", 200000)),
                        amp=str(cfg["page_finder"].get("amp", "auto")))
    reader = make_reader(cfg, device=a.device)
    r_axis = axis_dir = None
    if str(cfg.get("surfaces", {}).get("variant", "base")).lower() == "axis":
        if a.umbilicus is None or a.origin is None:
            raise SystemExit("surfaces.variant axis: give --umbilicus and --origin Z Y X of the crop")
        from p3d_entry.volume import Umbilicus
        half = (raw.shape[0] - 1) / 2.0
        umb = Umbilicus(a.umbilicus)
        r_axis = umb.r_axis([v + half for v in a.origin], cfg["surfaces"].get("axis_smooth_z", 150.0))
        axis_dir = umb.axis_dir(a.origin[0] + half)
    res = infer_crop(raw, a.centre_yx, cfg, dense=dense, reader=reader, pagefinder=pf, device=a.device,
                     out=a.out, face_orient=a.face_orient, r_axis=r_axis, axis_dir=axis_dir)
    print(json.dumps(res["info"]["counts"]))


def _input_files(cfg, umbilicus):
    """SHA-256 of the model files and the centre file, under the names config.json uses. A missing file is left to its loader."""
    paths = {f"{a}.{b}": resolve_path(cfg, cfg[a][b]) for a, b in
             (("page_finder", "body_checkpoint"), ("page_finder", "head_checkpoint"), ("reader", "weights"))}
    out = {}
    for name, path in dict(paths, umbilicus=umbilicus).items():
        if os.path.isfile(path):
            with open(path, "rb") as f:
                out[name] = "sha256 " + hashlib.file_digest(f, "sha256").hexdigest()
    return out


def cmd_volume(a):
    from p3d_entry.pagefinder import PageFinder
    from p3d_entry.reader import make_reader
    from p3d_entry.volume import ArraySource, Umbilicus, check_scan, run_volume
    cfg = load_config(a.config)
    _runtime(cfg, a.device)
    src = ArraySource(a.zarr, level=a.level)
    check_scan(src, cfg, log=lambda *_: None)  # before the models are loaded; run_volume checks again
    umb = Umbilicus(a.umbilicus)
    z0 = 0 if a.z0 is None else a.z0
    z1 = src.shape[0] if a.z1 is None else a.z1
    if not 0 <= z0 < z1 <= src.shape[0]:
        raise SystemExit(f"--z0 {z0} --z1 {z1}: the scan has slices 0 to {src.shape[0]} (--z1 is exclusive)")
    check_centre(umb, src, z0, z1)
    pf = PageFinder(resolve_path(cfg, cfg["page_finder"]["body_checkpoint"]),
                    resolve_path(cfg, cfg["page_finder"]["head_checkpoint"]), device=a.device,
                    cube=int(cfg.get("cube", 192)), stride=int(cfg.get("dense_stride", 2)),
                    half=float(cfg.get("dense_half", 0.5)),
                    chunk=int(cfg["page_finder"].get("chunk_points", 200000)),
                    amp=str(cfg["page_finder"].get("amp", "auto")))
    reader = make_reader(cfg, device=a.device)
    summary = run_volume(src, umb, cfg, z0, z1, a.out, reader=reader, pagefinder=pf, device=a.device,
                         y0=a.y0, y1=a.y1, x0=a.x0, x1=a.x1, input_files=_input_files(cfg, a.umbilicus),
                         workers=int(cfg.get("runtime", {}).get("workers", 0)) if a.workers is None else a.workers)
    if summary["problems"]:
        print("!!! OUTPUT INCOMPLETE (exit code 3): " + " | ".join(summary["problems"]), file=sys.stderr, flush=True)
        raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_cfg = os.path.join(HERE, "config.json")

    p = sub.add_parser("pagefinder", help="raw cube -> dense sheet/face/ink logits (.npz)")
    p.add_argument("--config", default=default_cfg)
    p.add_argument("--crop", required=True, help="raw uint8 .npy cube")
    p.add_argument("--out", required=True, help="output dense .npz")
    p.add_argument("--device", choices=("cuda", "cpu"), default=None, help="default: cuda if PyTorch sees a GPU, else cpu")
    p.set_defaults(func=cmd_pagefinder)

    p = sub.add_parser("crop", help="raw crop + centre -> ink.npy on the crop's grid")
    p.add_argument("--config", default=default_cfg)
    p.add_argument("--crop", required=True, help="raw uint8 .npy cube")
    p.add_argument("--centre-yx", required=True, nargs=2, type=float, metavar=("Y", "X"),
                   help="scroll centre on this crop, crop-local voxel units (y, x)")
    p.add_argument("--out", required=True, help="folder for ink.npy, surfaces.npz, run.json")
    p.add_argument("--umbilicus", default=None, help="umbilicus JSON; needed for surfaces.variant axis")
    p.add_argument("--origin", type=int, nargs=3, default=None, metavar=("Z", "Y", "X"),
                   help="crop origin in the volume; needed for surfaces.variant axis")
    p.add_argument("--dense", default=None, help="use an existing crop-local dense .npz instead of the page-finder")
    p.add_argument("--face-orient", action="store_true", dest="face_orient",
                   help="record whether the face output agrees with the centre rule")
    p.add_argument("--device", choices=("cuda", "cpu"), default=None, help="default: cuda if PyTorch sees a GPU, else cpu")
    p.set_defaults(func=cmd_crop)

    p = sub.add_parser("volume", help="volume or z-range -> blended uint8 probability OME-Zarr")
    p.add_argument("--config", default=default_cfg)
    p.add_argument("--zarr", required=True, help="input uint8 OME-Zarr, path or URL")
    p.add_argument("--umbilicus", required=True, help="organisers' umbilicus JSON (control_points x,y,z)")
    p.add_argument("--z0", type=int, default=None, help="first z of the output (default 0)")
    p.add_argument("--z1", type=int, default=None, help="end z, exclusive (default volume z size)")
    p.add_argument("--out", required=True, help="output OME-Zarr folder")
    p.add_argument("--device", choices=("cuda", "cpu"), default=None, help="default: cuda if PyTorch sees a GPU, else cpu")
    p.add_argument("--level", type=int, default=0, help="only 0 (full resolution) is accepted")
    p.add_argument("--y0", type=int, default=None, help="optional y sub-range (development/testing)")
    p.add_argument("--y1", type=int, default=None)
    p.add_argument("--x0", type=int, default=None, help="optional x sub-range (development/testing)")
    p.add_argument("--x1", type=int, default=None)
    p.add_argument("--workers", type=int, default=None, help="helper processes that keep the GPU busy; same output for "
                   "every number (default: runtime.workers in config.json, else 0 = none)")
    p.set_defaults(func=cmd_volume)
    a = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # progress lines appear at once, also in a log file
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    a.device = _device(a.device)
    a.func(a)


if __name__ == "__main__":
    main()
