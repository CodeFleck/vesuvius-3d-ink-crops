"""Reader interface: 21-plane uint8 slab in, probability map out.

The concrete reader here is Studio (see LICENSES.md); cropping, window and overlap averaging are adapted from its inference.py,
MIT, Copyright (c) 2026 Priyank Aranke. To swap in another reader, change this one
file and the ``reader.weights`` path in config.json. ``make_reader`` is the only entry point the
pipeline uses."""
from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

from .config import resolve_path


class SlabReader:
    """Interface: ``predict(slab21) -> float32 (H, W) probability map``. A reader with ``takes_need = True`` also accepts
    ``need`` (H, W) bool: only those pixels are used afterwards, so work that touches none of them may be left out.

    slab21 is uint8 (21, H, W); the surface sits at plane index 10."""

    def predict(self, slab21):
        raise NotImplementedError


class StudioReader(SlabReader):
    """Studio deep residual 3D U-Net, 16 central planes, 128 px tiles, Hann-weighted overlaps.

    Tiling, padding, blending and input scaling follow the reader's reference implementation:
    128 px tiles with 16 px reflect margin, 96 px centre, Hann 96 window, stride 64, input
    clamped to 0..200 then /255, sigmoid."""

    takes_need = True
    only_needed_tiles = False
    tile_step = 64
    trim_overhang = False

    def __init__(self, weights: str, planes=(3, 19), order="fwd", batch_size=8, amp="bf16", device="cpu", only_needed_tiles=False,
                 tile_step=64, trim_overhang=False):
        self.only_needed_tiles = bool(only_needed_tiles)
        self.tile_step, self.trim_overhang = int(tile_step), bool(trim_overhang)
        if not 16 <= self.tile_step <= 96:
            raise ValueError(f"config.json: reader.tile_step must be from 16 to 96, not {tile_step}")
        self.weights = weights
        self.p_lo, self.p_hi = int(planes[0]), int(planes[1])
        assert self.p_hi - self.p_lo == 16, "Studio reads exactly 16 planes"
        if order not in ("fwd", "rev"):
            raise ValueError(f'config.json: reader.order must be "fwd" or "rev", not {order!r}')
        self.order = order
        self.batch_size = int(batch_size)
        self.amp = amp
        self.device = device
        self.model = self._load(device)

    def _load(self, device):
        import torch
        vendor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
        import studio_model as SM
        m = SM.DeepResidualUNet(deeper=False)
        sd = m.state_dict()
        DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
        with open(self.weights, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            base = 8 + n
            seen = 0
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                f.seek(base + v["data_offsets"][0])
                buf = bytearray(f.read(v["data_offsets"][1] - v["data_offsets"][0]))
                sd[k].copy_(torch.frombuffer(buf, dtype=DT[v["dtype"]]).reshape(v["shape"]))
                seen += 1
        assert seen == len(sd), (seen, len(sd))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m.to(device)

    @staticmethod
    def _hann96():
        w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(96) + 0.5) / 96)
        return (w[:, None] * w[None, :]).astype(np.float32)

    @staticmethod
    def _crop128(arr, y, x):
        h, w = arr.shape[-2:]
        t = np.asarray(arr[:, max(0, y):min(h, y + 128), max(0, x):min(w, x + 128)])
        pad = ((0, 0), (max(0, -y), max(0, y + 128 - h)), (max(0, -x), max(0, x + 128 - w)))
        return np.pad(t, pad, mode="reflect") if any(a or b for a, b in pad) else t

    def _starts(self, size):
        """First pixels of the 96 px tile centres along one side. Without trim_overhang tiles may start in the last 96 pixels
        and hang over the edge; with it the last tile ends at the edge and nothing hangs over (a side under 96 px has one tile)."""
        last = max(size - 96, 0)
        return sorted({v for v in range(0, size, self.tile_step) if not self.trim_overhang or v <= last} | {last})

    def predict16(self, slab16, need=None):
        """(16, H, W) uint8 -> float32 (H, W) probability, 0 where the slab has no data.

        With only_needed_tiles a tile that covers no such pixel is not run, and the rest move together into full batches.
        Otherwise a batch in which no tile covers a pixel that has data and is in ``need`` is not run. The other batches stay exactly
        as they were (same tiles, same batch size): on a GPU the last bits of a result can depend on the batch size."""
        import torch
        assert slab16.ndim == 3 and slab16.shape[0] == 16, slab16.shape
        h, w = slab16.shape[-2:]
        if h < 2 or w < 2:
            return np.zeros((h, w), np.float32)
        res = np.zeros((h, w), np.float32)
        wt = np.zeros((h, w), np.float32)
        k = self._hann96()
        pos = [(y, x) for y in self._starts(h) for x in self._starts(w)]
        data = (slab16 != 0).any(0)
        used = data if need is None else data & need
        if self.only_needed_tiles:
            pos = [(y, x) for y, x in pos if used[y:y + 96, x:x + 96].any()]
        dev = torch.device(self.device)
        use_amp = self.amp in ("bf16", True, "auto") and dev.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.inference_mode():
            for i in range(0, len(pos), self.batch_size):
                chunk = pos[i:i + self.batch_size]
                if not any(used[y:y + 96, x:x + 96].any() for y, x in chunk):
                    continue
                t = torch.from_numpy(np.stack([self._crop128(slab16, y - 16, x - 16) for y, x in chunk])[:, None]
                                     .astype(np.float32)).to(dev).clamp_(0, 200).div_(255)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                    p = self.model(t)
                p = p.float()[:, 0, 16:112, 16:112].sigmoid().cpu().numpy()
                for (y, x), q in zip(chunk, p):
                    hh, ww = min(96, h - y), min(96, w - x)
                    res[y:y + hh, x:x + ww] += q[:hh, :ww] * k[:hh, :ww]
                    wt[y:y + hh, x:x + ww] += k[:hh, :ww]
        res = np.where(wt > 0, res / np.maximum(wt, 1e-12), 0).astype(np.float32)
        res[~data] = 0
        return res

    def predict(self, slab21, need=None):
        assert slab21.shape[0] == 21, slab21.shape
        s = np.ascontiguousarray(slab21[self.p_lo:self.p_hi]) if self.order == "fwd" \
            else np.ascontiguousarray(slab21[self.p_lo:self.p_hi][::-1])
        if min(s.shape[1:]) < 34:
            return np.full(s.shape[1:], np.nan, np.float32)
        return self.predict16(s, need)


def make_reader(cfg: dict, device="cpu") -> SlabReader:
    """Build the reader named in config.json."""
    rcfg = cfg["reader"]
    name = str(rcfg.get("name", "studio")).lower()
    if name == "studio":
        return StudioReader(resolve_path(cfg, rcfg["weights"]), planes=rcfg.get("planes", [3, 19]),
                            order=str(rcfg.get("order", "fwd")), batch_size=int(rcfg.get("batch_size", 8)),
                            amp=str(rcfg.get("amp", "bf16")), device=device,
                            only_needed_tiles=rcfg.get("only_needed_tiles", False),
                            tile_step=rcfg.get("tile_step", 64), trim_overhang=rcfg.get("trim_overhang", False))
    raise ValueError(f"unknown reader {name!r}: implement a SlabReader in reader.py and set reader.weights")
