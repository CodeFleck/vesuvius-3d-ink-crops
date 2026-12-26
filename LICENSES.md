# Licences and credits

Read at the sources on 26 December 2026. Where a source states no licence, this file says so.

## In short

| what | licence | text |
|---|---|---|
| Our own code: everything not named below | MIT | `LICENSE` |
| Our own weights: `weights/student2_frozen_s0_last.pt` | CC BY-NC 4.0 | `LICENSE-weights-and-data.txt` |
| Our own data: `training_segments.txt`, `TRAINING_DATA.md`, the `.csv` files in `training/`, and `points.npz` (published separately) | CC BY-NC 4.0 | `LICENSE-weights-and-data.txt` |
| Centre files in `umbilicus/` | CC BY-NC 4.0 or MIT, by file | `umbilicus/README.md` |
| Third-party code in `p3d_entry/vendor/` | its own licences, next section | `p3d_entry/vendor/` |

`LICENSE` (MIT) does not cover the weights, the data, `umbilicus/` or `p3d_entry/vendor/`. CC BY-NC 4.0 allows non-commercial use only.

## Third-party code in this package

**DINOVOL**, `p3d_entry/vendor/dinovol_2/`: unchanged copy of the files our program needs, from
https://github.com/ScrollPrize/villa, folder `dinovol/dinovol_2`, commit
`baf5e605bb42a3d55a62b7c5c728e0908137225c` (later versions in that repository differ). Its licence files sit beside it, renamed:

| original name | name here |
|---|---|
| `LICENSE` | `dinovol_LICENSE.txt` |
| `THIRD_PARTY_NOTICES.md` | `dinovol_THIRD_PARTY_NOTICES.md` |
| `LICENSES/Apache-2.0.txt` | `dinovol_LICENSES_Apache-2.0.txt` |
| `LICENSES/DINOv3-LICENSE.md` | `dinovol_LICENSES_DINOv3-LICENSE.md` |

| files under `dinovol_2/` | licence | copyright |
|---|---|---|
| `model/model.py` | Apache-2.0, from DINOv2, modified by the DINOVOL authors | Meta Platforms, Inc. and affiliates |
| `model/dinov2_eva.py`, `model/patch_encode_decode.py` | Apache-2.0, from dynamic-network-architectures, modified by the DINOVOL authors | 2022 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany |
| `model/rope.py` | DINOv3 License Agreement, from DINOv3, modified by the DINOVOL authors | Meta Platforms, Inc. and affiliates |
| all others | MIT | 2024 Vesuvius Challenge |

The DINOv3 License Agreement is not a standard open-source licence: it binds whoever uses or passes on that file, and it
excludes some uses (section 1.b). This work uses DINO Materials from Meta (DINOv3), through `model/rope.py`.

**Studio network**, `p3d_entry/vendor/studio_model.py`: unchanged copy of `studio-multiscroll-cpt-20261023/hf/model.py` from
https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt. MIT, Copyright (c) 2026 Priyank Aranke, text in
`p3d_entry/vendor/studio_LICENSE.txt`.

**Parts of our own files adapted from the two projects above:**

- `p3d_entry/reader.py`: tile cropping, Hann window and overlap averaging, from Studio's `hf/inference.py` (MIT, Priyank Aranke).
- `p3d_entry/pagefinder.py`: `PointLogitHead.forward_points`, from `PointDenseHead` in DINOVOL's `model/model.py` (Apache-2.0,
  header of that file). Changed: one 3-value output layer replaces the two original ones.

## Weights

| file | in this package? | licence |
|---|---|---|
| `weights/student2_frozen_s0_last.pt`, page-finder head | yes | CC BY-NC 4.0 for our work. Training started from the dense head inside the DINOVOL checkpoint below (24 of its weight arrays, all changed by the training; the output layer is new) |
| `teacher_step_640000.pt`, DINOVOL body, https://huggingface.co/scrollprize/dinovol_8um_ps192_102126 | no, `fetch_weights.py` downloads it | **None stated** at the source: no model card, licence file or licence tag. The prize page allows the DINOVOL checkpoints as "a teacher, an initialisation or a component" |
| `studio-softloss-20261023-ema.safetensors`, Studio reader, GitHub release `studio-softloss-20261023` of the Studio repository | no, `fetch_weights.py` downloads it | CC BY-NC 4.0 (Studio `README.md`, "License"), by Priyank Aranke |

## Data

The page-finder head was trained on scans, segment meshes and scan-to-scan transforms of PHerc0139, PHerc0500P2 and PHerc0814 from the
Vesuvius Challenge open data bucket, `s3://vesuvius-challenge-open-data/`; PHerc0009B was used for scoring only. All are CC BY-NC 4.0:

- the bucket's `LICENSE.txt` is the text of CC BY-NC 4.0, and its catalogue `metadata.json` gives "CC BY-NC 4.0" for every volume of
  these four scrolls;
- the catalogue's schema says: "Derived artifacts follow the license of the volume they were computed from";
- https://scrollprize.org/data says: "CC-BY-NC 4.0 (unless otherwise noted for specific assets)". The catalogue notes nothing else for
  the meshes we used.

**What we changed.** `points.npz` holds label points computed from the mesh vertices: carried into the coarse scans with the published
transforms, shifted along the sheet normal, thinned out and labelled. No scan voxels and no mesh files are included. `training/cubes.csv`
and `training_segments.txt` list positions and segment names.

**Credit:** Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone,
Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT
Scans of Herculaneum Papyri*. Vesuvius Challenge. https://scrollprize.org/data. They do not endorse this work.

What the Studio reader was trained on, and under which licences, is described in the Studio repository.

## Python packages (installed by pip, not copied here)

torch BSD-3-Clause; numpy BSD; scipy BSD; einops MIT; timm Apache-2.0; numcodecs MIT; vc-delta3d MIT; Pillow MIT-CMU.
