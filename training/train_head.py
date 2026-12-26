#!/usr/bin/env python3
"""Train the page-finder head, the only part of this entry that we trained ourselves.

  python training/train_head.py fetch --data DIR              get the 1125 scan cubes (8 GB) from the public bucket
  python training/train_head.py score --data DIR              score the head in weights/ on the cubes never trained on
  python training/train_head.py train --data DIR --out DIR    train a new head (2400 steps, seed 0), then score it

First install the requirements and run fetch_weights.py (README.md one folder up). DIR must hold points.npz, the teaching points
(see README.md here); `fetch` works without it. `score` and `train` need a GPU with CUDA and about 6 GB of free graphics memory. After
an interruption run the same command again: `fetch` skips the cubes that are there, `train` goes on from the last saved step (every
100th), scoring starts over. The body (public DINOVOL checkpoint) stays frozen. Cubes, their split and their coordinates are in cubes.csv;
no cube is from a judged scroll.

One step = one cube: a scroll is drawn at random, then one of its training cubes, then up to 20,000 of its points. Loss: the mean
of the binary cross-entropies of `sheet` and `face`. AdamW, learning rate 1e-3 with 5% linear warm-up and cosine decay, weight decay
0.05 on weights only, gradient norm limited to 1. The head starts from the checkpoint's own dense head; its last layer is new
and starts from random numbers set by --seed. Two runs on a GPU, or on two kinds of GPU, need not agree in the last digits."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from p3d_entry import pagefinder as PF  # noqa: E402
from p3d_entry.config import load_config, resolve_path  # noqa: E402

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
EDGE, STEPS, POINTS_PER_STEP, LR, WEIGHT_DECAY, CLIP, WARMUP = 192, 2400, 20000, 1e-3, 0.05, 1.0, 0.05
TRAINED = ("sheet", "face")  # the third output, `ink`, gets no loss and is not used
SPLITS = ("train", "eval_seg", "eval_scroll")  # as numbered in points.npz


def cubes():
    with open(os.path.join(HERE, "cubes.csv"), newline="", encoding="utf-8") as f:
        return [dict(r, origin=tuple(int(r["origin_" + a]) for a in "zyx")) for r in csv.DictReader(f)]


def cube_file(data, c):
    return os.path.join(data, "cubes", c["id"] + ".npy")


def cube_there(data, c):
    """The cube file exists and has the full size (.npy: 128 bytes of header, then one byte per voxel)."""
    p = cube_file(data, c)
    return os.path.exists(p) and os.path.getsize(p) == 128 + EDGE ** 3


def fetch(data):
    """Scan cubes as uint8 .npy; the cubes for scoring come first. A cube that is there is skipped, a cut-off file is fetched again."""
    from p3d_entry.volume import ArraySource
    os.makedirs(os.path.join(data, "cubes"), exist_ok=True)
    todo = sorted((c for c in cubes() if not cube_there(data, c)), key=lambda c: c["split"] == "train")
    print(f"{len(todo)} of {len(cubes())} cubes to fetch", flush=True)

    def one(c):
        a, p = src[c["volume"]].read_crop_noting_cuts(c["origin"], EDGE)[0], cube_file(data, c)
        np.save(p + ".tmp.npy", a)
        os.replace(p + ".tmp.npy", p)
    t0 = time.time()
    try:
        src = {v: ArraySource(BUCKET + v) for v in sorted({c["volume"] for c in todo})}
        with ThreadPoolExecutor(4) as ex:
            for i, _ in enumerate(ex.map(one, todo), 1):
                if i % 50 == 0 or i == len(todo):
                    print(f"{i} of {len(todo)} cubes, {time.time() - t0:.0f} s", flush=True)
    except (OSError, ValueError) as e:
        raise SystemExit(f"stopped: {e}\nThe finished cubes are kept. Run the same command again to go on")


class Points:
    def __init__(self, data):
        path = os.path.join(data, "points.npz")
        if not os.path.exists(path):
            raise SystemExit(f"{path} is missing: see README.md in the folder of this script")
        try:
            z = np.load(path)
            self.ids, self.split, self.scroll = [str(v) for v in z["cube_id"]], z["split"], z["scroll_id"]
            self.start = np.r_[0, np.cumsum(z["npts"])].astype(np.int64)
            self.pos, self.target, self.label = z["pos"], z["target"], z["label"]
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile, zlib.error) as e:
            raise SystemExit(f"{path} is damaged or not the right file ({e}): get it again")
        if {c["id"]: c["split"] for c in cubes()} != {i: SPLITS[s] for i, s in zip(self.ids, self.split)}:
            raise SystemExit("points.npz and cubes.csv do not belong together")
        missing = [i for i in self.ids if not cube_there(data, dict(id=i))]
        if missing:
            raise SystemExit(f"{len(missing)} cubes are missing or cut off: run `fetch` first")
        self.data = data

    def cube(self, i):
        return np.load(cube_file(self.data, dict(id=self.ids[i])))


def features(bb, raw):
    """The frozen body's output for one cube."""
    import torch
    x = torch.from_numpy(PF.robust_norm_u8(raw))[None, None].cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = bb(x, masks=None, is_training=True)
    g = EDGE // 8
    return out["x_norm_patchtokens"].reshape(1, g, g, g, -1), out["embed_skips"]


def logits(head, feats, pos):
    import torch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return head.forward_points(*feats, torch.from_numpy(np.ascontiguousarray(pos))[None].cuda(), (EDGE,) * 3)["logits"][0].float()


def auc(score, y):
    """Chance that a random positive point scores above a random negative one; ties count half."""
    from scipy.stats import rankdata
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((rankdata(score)[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def evaluate(bb, head, P):
    """AUC of `sheet` and `face`, pooled over the points of the cubes that were never trained on."""
    import torch
    head.eval()
    got = {}
    for i in np.flatnonzero(P.split != 0):
        s = slice(P.start[i], P.start[i + 1])
        feats, pos = features(bb, P.cube(i)), P.pos[s]
        with torch.no_grad():
            v = np.concatenate([logits(head, feats, pos[j:j + 50000]).cpu().numpy() for j in range(0, len(pos), 50000)])
        del feats  # not two cubes in graphics memory at a time
        for t, name in enumerate(TRAINED):
            m = P.target[s] == t
            got.setdefault((SPLITS[P.split[i]], name), []).append((v[m, t], P.label[s][m]))
    head.train()
    return {f"{a} {b}": round(auc(*map(np.concatenate, zip(*v))), 4) for (a, b), v in sorted(got.items())}


def new_head(body_checkpoint, cfg):
    """Our head, started from the checkpoint's own dense head; only the last layer has no counterpart there."""
    import torch
    teacher = torch.load(body_checkpoint, map_location="cpu", weights_only=True)["teacher"]
    head = PF.make_head(cfg)
    r = head.load_state_dict({k[len("dense_head."):]: v for k, v in teacher.items() if k.startswith("dense_head.")}, strict=False)
    if set(r.missing_keys) != {"logit_proj.weight", "logit_proj.bias"} or any(
            not k.startswith(("obj_proj.", "ink_proj.")) for k in r.unexpected_keys):
        raise SystemExit(f"unexpected checkpoint: missing {r.missing_keys}, left over {r.unexpected_keys}")
    return head.cuda().train()


def train(P, bb, head, out, steps, seed):
    import torch
    import torch.nn.functional as F
    os.makedirs(out, exist_ok=True)
    named = list(head.named_parameters())
    plain = [p for n, p in named if p.ndim <= 1 or "norm" in n.lower()]
    decayed = [p for n, p in named if not (p.ndim <= 1 or "norm" in n.lower())]
    opt = torch.optim.AdamW([dict(params=plain, weight_decay=0.0), dict(params=decayed, weight_decay=WEIGHT_DECAY)], lr=LR,
                            betas=(0.9, 0.999), eps=1e-8)
    last, log_file, step0 = os.path.join(out, "last.pt"), os.path.join(out, "log.jsonl"), 0
    if os.path.exists(last):
        try:
            st = torch.load(last, map_location="cpu", weights_only=True)
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as e:
            raise SystemExit(f"{last} cannot be read ({e}). If it is damaged, delete it to start this training again")
        if (st.get("seed", seed), st.get("steps", steps)) != (seed, steps):
            raise SystemExit(f"{last} was made with --seed {st.get('seed')} --steps {st.get('steps')}: use the same, or another --out")
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        step0 = int(st["step"])
        print(f"continuing after step {step0} of {steps}", flush=True)
    rows = []
    if step0 and os.path.exists(log_file):  # steps after the last saved one are done again: drop their lines
        with open(log_file, encoding="utf-8") as f:
            rows = f.readlines()[:step0]
    by_scroll = [np.flatnonzero((P.split == 0) & (P.scroll == s)) for s in np.unique(P.scroll[P.split == 0])]
    warm, t0 = max(1, round(WARMUP * steps)), time.time()
    with open(log_file, "w", encoding="utf-8") as log:
        log.writelines(rows)
        for step in range(step0, steps):
            rng = np.random.default_rng([seed, 0, step])
            group = by_scroll[int(rng.integers(len(by_scroll)))]
            i = int(group[int(rng.integers(len(group)))])
            a, b = int(P.start[i]), int(P.start[i + 1])
            sel = a + np.random.default_rng([seed, 0, step, 1]).choice(b - a, min(POINTS_PER_STEP, b - a), replace=False)
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g in opt.param_groups:
                g["lr"] = LR * f
            v = logits(head, features(bb, P.cube(i)), P.pos[sel])
            target, label = torch.from_numpy(P.target[sel]).cuda(), torch.from_numpy(P.label[sel].astype(np.float32)).cuda()
            parts = [F.binary_cross_entropy_with_logits(v[target == t, t], label[target == t])
                     for t in range(len(TRAINED)) if bool((target == t).any())]
            loss = sum(parts) / len(parts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), CLIP)
            opt.step()
            log.write(json.dumps(dict(step=step + 1, cube=P.ids[i], points=len(sel), loss=round(float(loss.detach()), 5))) + "\n")
            if (step + 1) % 100 == 0 or step + 1 == steps:
                log.flush()
                torch.save(dict(step=step + 1, steps=steps, arm="frozen", seed=seed, head=head.state_dict(), opt=opt.state_dict()),
                           last + ".tmp")
                os.replace(last + ".tmp", last)
                print(f"step {step + 1} of {steps}, loss {float(loss.detach()):.4f}, {time.time() - t0:.0f} s", flush=True)
    return last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fetch", "score", "train"))
    ap.add_argument("--data", required=True, help="folder with points.npz; the cubes go into its folder cubes/")
    ap.add_argument("--out", help="train: folder for last.pt, log.jsonl and scores.json")
    ap.add_argument("--head", help="score: another head than the one config.json names")
    ap.add_argument("--steps", type=int, default=STEPS, help="train: number of steps (2400)")
    ap.add_argument("--seed", type=int, default=0, help="train: random seed (0)")
    a = ap.parse_args()
    if a.what == "fetch":
        return fetch(a.data)
    if a.what == "train" and not a.out:
        ap.error("train needs --out")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("a GPU with CUDA is needed (about 6 GB free) and a PyTorch with GPU support "
                         "(on Windows: see Install in README.md of the package)")
    torch.manual_seed(a.seed)
    cfg = load_config(os.path.join(os.path.dirname(HERE), "config.json"))
    body = resolve_path(cfg, cfg["page_finder"]["body_checkpoint"])
    path = a.head or resolve_path(cfg, cfg["page_finder"]["head_checkpoint"])
    for p in (body,) if a.what == "train" else (body, path):
        if not os.path.exists(p):
            raise SystemExit(f"{p} is missing" + ("" if p == a.head else ": run fetch_weights.py first"))
    P = Points(a.data)
    bb, mcfg = PF.load_backbone(body, device="cuda")
    if a.what == "train":
        path = train(P, bb, new_head(body, mcfg), a.out, a.steps, a.seed)
    head, step = PF.load_head(path, mcfg, device="cuda")
    res = dict(head=os.path.basename(path), step=step, auc=evaluate(bb, head, P))
    print(json.dumps(res))
    if a.what == "train":
        with open(os.path.join(a.out, "scores.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
