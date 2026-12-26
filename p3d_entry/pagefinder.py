"""Page-finder: raw uint8 192^3 cube -> dense sheet / face / ink logits.

Plain PyTorch on CPU or CUDA. No network, no files read except the two weight
checkpoints named in config.json. The network code is the public DINOVOL implementation
under ``vendor/dinovol_2`` (see LICENSES.md). ``PointLogitHead.forward_points`` below is adapted from
``PointDenseHead`` in its ``model/model.py``: Apache-2.0, see that file's header.

The function to call is ``predict_cube(raw_uint8, cfg, device="cpu")``. It returns
``sheet``, ``face`` and ``ink`` float32 arrays of shape (cube/2, cube/2, cube/2), the logits
at cube-local voxel coordinates (2i+0.5, 2j+0.5, 2k+0.5) in z, y, x order.
"""
from __future__ import annotations

import os
import sys

import numpy as np

TARGETS = ("sheet", "face", "ink")
DEFAULT_CUBE = 192
DENSE_STRIDE = 2
DENSE_HALF = 0.5
DENSE_CHUNK = 200000


def robust_norm_vc(x):
    """Training normaliser: 1..99 percentile clip then (x - median) / (1.4826 * MAD), float32 out.

    The same function was used to train the head."""
    v = np.asarray(x, dtype=np.float32).astype(np.float64).ravel()
    sd = v.std()
    lo, hi = np.percentile(v, [1, 99])
    v = np.clip(v, lo, hi)
    c = np.percentile(v, 50)
    mad = np.percentile(np.abs(v - c), 50)
    sc = 1.4826 * mad
    if not (np.isfinite(sc) and sc >= 1e-6):
        sc = sd if (np.isfinite(sd) and sd >= 1e-6) else ((hi - lo) / 2 if abs(hi - lo) / 2 >= 1e-6 else 1.0)
    return ((v - c) / sc).astype(np.float32).reshape(np.shape(x))


def _pct(vals, cum, q):
    """np.percentile (linear) of the multiset given by ascending vals and cumulative counts."""
    h = (q / 100.0) * (cum[-1] - 1)
    k = int(np.floor(h))
    g = h - k
    a = vals[np.searchsorted(cum, k, side="right")]
    b = vals[np.searchsorted(cum, min(k + 1, cum[-1] - 1), side="right")]
    return b - (b - a) * (1 - g) if g >= 0.5 else a + (b - a) * g


def robust_norm_u8(raw):
    """Same float32 array as robust_norm_vc for uint8 input, from a histogram instead of sorting every voxel."""
    n = np.bincount(raw.ravel(), minlength=256).astype(np.int64)
    cum = np.cumsum(n)
    tab = np.arange(256, dtype=np.float64)
    lo, hi = _pct(tab, cum, 1), _pct(tab, cum, 99)
    tc = np.clip(tab, lo, hi)
    c = _pct(tc, cum, 50)
    dev = np.abs(tc - c)
    o = np.argsort(dev, kind="stable")
    sc = 1.4826 * _pct(dev[o], np.cumsum(n[o]), 50)
    if not (np.isfinite(sc) and sc >= 1e-6):
        return robust_norm_vc(raw)
    return ((tc - c) / sc).astype(np.float32)[raw]


def dense_grid_points(stride=DENSE_STRIDE, size=DEFAULT_CUBE, half=DENSE_HALF):
    """Coordinates of the dense output grid: index (i,j,k) is voxel (stride*i+half, ...) in z, y, x."""
    assert size % stride == 0, f"{size} voxels do not divide by stride {stride}"
    g = size // stride
    idx = np.stack(np.meshgrid(np.arange(g), np.arange(g), np.arange(g), indexing="ij"), -1).reshape(-1, 3)
    return (idx * stride + half).astype(np.float32), g


def _vendor_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")


def _add_vendor():
    v = _vendor_dir()
    if v not in sys.path:
        sys.path.insert(0, v)


def make_head(cfg):
    """3-logit point head: the stock PointDenseHead with its two readouts replaced by one linear 3-logit readout."""
    import torch
    _add_vendor()
    from dinovol_2.model.model import PointDenseHead

    class PointLogitHead(PointDenseHead):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.logit_proj = torch.nn.Linear(self.hidden_dim, len(TARGETS))
            del self.obj_proj, self.ink_proj

        def forward_points(self, token_grid, skips, point_coordinates, input_shape):
            from dinovol_2.ops.point_embeddings import sample_grid_points
            dtype = token_grid.dtype
            tokens = sample_grid_points(token_grid, point_coordinates, input_shape)
            fpn_pts = self.fpn_norm(self._sample_fpn_points(token_grid, skips, point_coordinates, input_shape))
            skip_parts = [norm(sample_grid_points(level.permute(0, 2, 3, 4, 1), point_coordinates, input_shape).to(dtype))
                          for norm, level in zip(self.skip_norms, skips)]
            tokens_cast = tokens.to(dtype)
            trunk = self.trunk_norm(self.mlp(torch.cat([tokens_cast, *skip_parts, fpn_pts], dim=-1)) + self.token_shortcut(tokens_cast))
            return {"logits": self.logit_proj(trunk), "tokens": tokens}

    d = dict(cfg.get("dense_head") or {})
    return PointLogitHead(int(cfg["embed_dim"]), tuple(cfg["deeper_embed_stage_channels"][:-1]),
                          hidden_dim=int(d.get("hidden_dim", 256)), out_dim=int(d.get("out_dim", 64)),
                          ink_dim=int(d.get("ink_dim", 32)))


def load_backbone(body_checkpoint: str, device="cpu"):
    """DINOVOL teacher backbone loaded strictly from the body checkpoint. Returns (bb, model_cfg)."""
    import torch
    _add_vendor()
    from dinovol_2.model.model import DinoVitStudentTeacher
    ckpt = torch.load(body_checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["model"] if "model" in ckpt else ckpt["config"]["model"])
    bb = DinoVitStudentTeacher._build_backbone(cfg)
    bb.return_embed_skips = True
    sd = {k[len("backbone."):]: v for k, v in ckpt["teacher"].items() if k.startswith("backbone.")}
    missing, unexpected = bb.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (list(missing)[:5], list(unexpected)[:5])
    bb.eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    return bb.to(device), cfg


def load_head(head_checkpoint: str, cfg: dict, device="cpu"):
    """Trained page-finder head from a checkpoint whose ``head`` key matches PointLogitHead strictly."""
    import torch
    st = torch.load(head_checkpoint, map_location="cpu", weights_only=True)
    arm = st.get("arm", "frozen")
    assert arm == "frozen" and "bb" not in st, "this head belongs to a trainable body, not the frozen body"
    head = make_head(cfg)
    res = head.load_state_dict(st["head"], strict=True)
    assert not res.missing_keys and not res.unexpected_keys, (res.missing_keys[:5], res.unexpected_keys[:5])
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head.to(device), int(st.get("step", -1))


class PageFinder:
    """Frozen body + trained head. Load once per device and call predict()."""

    def __init__(self, body_checkpoint: str, head_checkpoint: str, device="cpu", cube=DEFAULT_CUBE,
                 stride=DENSE_STRIDE, half=DENSE_HALF, chunk=DENSE_CHUNK, amp="auto", verbose=False):
        self.device = device
        self.cube = int(cube)
        self.stride = int(stride)
        self.half = float(half)
        self.chunk = int(chunk)
        self.amp = amp
        self.verbose = verbose
        self.bb, self.model_cfg = load_backbone(body_checkpoint, device=device)
        self.head, self.head_step = load_head(head_checkpoint, self.model_cfg, device=device)
        self.loaded = True

    def _points(self):
        return dense_grid_points(self.stride, self.cube, self.half)

    def predict(self, raw_uint8):
        """raw uint8 (cube, cube, cube) zyx -> dict of float32 dense arrays sheet/face/ink [g,g,g]."""
        import torch
        raw = np.asarray(raw_uint8)
        if raw.dtype != np.uint8:
            raise ValueError(f"raw cube must be uint8, got {raw.dtype}")
        if raw.shape != (self.cube, self.cube, self.cube):
            raise ValueError(f"raw cube must be {self.cube}^3, got {raw.shape}")
        xn = robust_norm_u8(raw)
        x = torch.from_numpy(xn)[None, None].to(self.device)
        s = self.cube
        gt = s // 8
        pos, g = self._points()
        use_amp = self.device != "cpu" and self.amp in ("auto", "bf16", True)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else None
        parts = []
        with torch.inference_mode():
            if ctx is not None:
                with ctx:
                    out = self.bb(x, masks=None, is_training=False)
            else:
                out = self.bb(x, masks=None, is_training=False)
            grid = out["x_norm_patchtokens"].reshape(1, gt, gt, gt, -1)
            for i in range(0, len(pos), self.chunk):
                c = torch.from_numpy(np.ascontiguousarray(pos[i:i + self.chunk]))[None].to(self.device)
                if ctx is not None:
                    with ctx:
                        logits = self.head.forward_points(grid, out["embed_skips"], c, (s, s, s))["logits"][0].float()
                else:
                    logits = self.head.forward_points(grid, out["embed_skips"], c, (s, s, s))["logits"][0].float()
                parts.append(logits.cpu().numpy())
            del out, grid
        lt = np.concatenate(parts, 0).reshape(g, g, g, len(TARGETS))
        return {name: lt[..., i].astype(np.float32) for i, name in enumerate(TARGETS)}


def predict_cube(raw_uint8, cfg: dict, device="cpu") -> dict:
    """One-call page-finder: weights and settings come from ``cfg`` (config.json). Reloads weights every call.

    Long-running callers should construct ``PageFinder`` once and reuse it."""
    from .config import resolve_path
    pf_cfg = cfg["page_finder"]
    pf = PageFinder(resolve_path(cfg, pf_cfg["body_checkpoint"]), resolve_path(cfg, pf_cfg["head_checkpoint"]),
                    device=device, cube=int(cfg.get("cube", DEFAULT_CUBE)),
                    stride=int(cfg.get("dense_stride", DENSE_STRIDE)), half=float(cfg.get("dense_half", DENSE_HALF)),
                    chunk=int(pf_cfg.get("chunk_points", DENSE_CHUNK)), amp=str(pf_cfg.get("amp", "auto")))
    return pf.predict(raw_uint8)
