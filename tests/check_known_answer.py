"""Optional known-answer comparison against files the caller supplies.

Examples (all paths supplied by the caller; nothing scan-specific is embedded):

  python tests/check_known_answer.py pagefinder --config config.json --cube cube.npy \
      --reference dense_ref.npz --out comparison_pagefinder.json

  python tests/check_known_answer.py ink --reference-ink ink_ref.npz --prediction-ink out_dir/ink.npy \
      --out comparison_ink.json

The dense reference is an npz with float16 `sheet`/`face` arrays of shape (96,96,96). The ink
reference is either a full float16/float32 .npy with NaN for unpainted voxels or an npz with
`idx`, `val`, `shape` (flat indices of painted voxels)."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def compare_arrays(ref, pred):
    ref = np.asarray(ref, np.float32)
    pred = np.asarray(pred, np.float32)
    both = np.isfinite(ref) & np.isfinite(pred)
    d = np.abs(ref[both] - pred[both])
    return dict(ref_painted=int(np.isfinite(ref).sum()), pred_painted=int(np.isfinite(pred).sum()),
                missing_in_pred=int((np.isfinite(ref) & ~np.isfinite(pred)).sum()),
                extra_in_pred=int((~np.isfinite(ref) & np.isfinite(pred)).sum()),
                both=int(both.sum()),
                corr=float(np.corrcoef(ref[both], pred[both])[0, 1]) if both.sum() > 1 else None,
                max_abs_diff=float(d.max()) if d.size else None,
                mean_abs_diff=float(d.mean()) if d.size else None,
                rmse=float(np.sqrt(np.mean(d * d))) if d.size else None)


def load_sparse(path):
    z = np.load(path)
    if "idx" in z.files:
        a = np.full(int(np.prod(z["shape"])), np.nan, np.float32)
        a[z["idx"].astype(np.int64)] = z["val"].astype(np.float32)
        return a.reshape(tuple(int(v) for v in z["shape"]))
    if "ink" in z.files:
        return z["ink"]
    raise ValueError(f"{path}: expected idx/val/shape or ink")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pagefinder")
    p.add_argument("--config", required=True)
    p.add_argument("--cube", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("ink")
    p.add_argument("--reference-ink", required=True)
    p.add_argument("--prediction-ink", required=True)
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "pagefinder":
        from p3d_entry.config import load_config, resolve_path
        from p3d_entry.pagefinder import PageFinder
        cfg = load_config(a.config)
        pf = PageFinder(resolve_path(cfg, cfg["page_finder"]["body_checkpoint"]),
                        resolve_path(cfg, cfg["page_finder"]["head_checkpoint"]), device=a.device)
        out = pf.predict(np.load(a.cube))
        ref = np.load(a.reference)
        res = {}
        for name in ("sheet", "face"):
            r = ref[name].astype(np.float32)
            p = out[name]
            both = np.isfinite(r) & np.isfinite(p)
            res[name] = dict(corr=float(np.corrcoef(r[both], p[both])[0, 1]),
                             max_abs_diff=float(np.abs(r - p).max()),
                             mean_abs_diff=float(np.abs(r - p).mean()),
                             flip_flag=float(((r > 0) != (p > 0)).mean()),
                             flip_count=int(((r > 0) != (p > 0)).sum()),
                             n=int(r.size))
        rep = res
    else:
        ref = np.load(a.reference_ink) if a.reference_ink.endswith(".npy") else load_sparse(a.reference_ink)
        pred = np.load(a.prediction_ink) if a.prediction_ink.endswith(".npy") else load_sparse(a.prediction_ink)
        rep = compare_arrays(ref, pred)
    text = json.dumps(rep, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
