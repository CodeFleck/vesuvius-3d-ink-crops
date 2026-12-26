# Reading ink in 3D, one crop at a time

The idea behind this project is pretty simple: take a small cube of a scroll scan, find the papyrus sheets inside it, run an ink detection model on each sheet, and project the results back into 3D.

I use the same model weights and settings for every scroll. So far, I haven't managed to read ten consecutive letters on any scroll with this approach.

## How it works

The program takes a 192 × 192 × 192 voxel crop (about 1.8 mm per side at 9.362 µm) and the scroll's centre line. It doesn't use any other information from outside the crop.

1. **Find the sheets.** I use the organisers' public DINOVOL model to detect where the papyrus is. Most of the model remains untouched. I only fine-tuned a small part at the end, starting from DINOVOL's existing weights (only its very last layer is new).
2. **Build the surfaces.** I connect pieces that belong to the same sheet and try to extend each surface across the crop.
3. **Figure out which side to read.** In most cases, this is the side facing the centre of the scroll. When that's not clear, I look at the direction of the papyrus fibres, which run around the roll on the written side.
4. **Detect the ink.** I extract 16 thin layers around each surface and feed them into Studio, Priyank Aranke's public ink detection model, without modifying it.
5. **Put the ink back into 3D.** I project the ink up to 3 voxels on either side of the surface. If two sheets overlap, the closest one takes priority.

Neighbouring crops overlap by 64 voxels, and their results are combined using a fixed weighted average. I don't try to connect sheets across different crops.

My contribution is the fine-tuning in step 1, the implementation of steps 2, 3 and 5, and the infrastructure for processing entire volumes.

The scans and sheet meshes come from the Vesuvius Challenge. All licences are listed in `LICENSES.md`.

## Training data

I trained the sheet detection model on 892 cubes from three scrolls:

- PHerc. 0139: 229 cubes
- PHerc. 0814: 144 cubes
- PHerc. 0500P2: 519 cubes

This training is only for finding papyrus sheets, not detecting ink. All cube coordinates are available in `training/cubes.csv`. None of these cubes comes from a judged scroll.

According to Studio's author, the model was trained on PHerc. 0814, 0841, 0009B, 0139, 0500P2, 0343P, 0172, 1667, Paris 4, MAN5 and opened fragments. None of these is a judged scroll. The author's [repository](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) provides links to the full training data and explicitly mentions that PHerc. 0211 was excluded.

DINOVOL was trained by the organisers using scans that include judged scrolls, but the competition rules explicitly allow this model. I also looked at judged scrolls while choosing some of my settings, which is allowed, but I didn't train anything on them.

The training scripts are available in `training/` if anyone wants to reproduce my results. I was able to recreate the exact training points from the public data and repeat the training in about 12 minutes on a single RTX 5080.

The four evaluation scores differed from the original run by less than 0.004 (where 0.5 is chance and 1 is perfect). The resulting weights aren't identical because I didn't record the random starting values of that new last layer in my first training run.

Training points: [points.npz](https://github.com/CodeFleck/vesuvius-3d-ink-crops/releases/download/v1.0/points.npz) (714 MB)

## Settings and performance

All settings are in `config.json`.

For viewing the results, I recommend a slab of 7 layers, from 3 voxels below to 3 voxels above the written surface (roughly 66 µm), using maximum intensity projection.

On my RTX 5080, processing an area with a lot of sheets took:

- 4.3 seconds per crop with 8 workers.
- 4.7 seconds per crop with 3 workers reading the scan over the internet.

Based on the first number, I estimate it would take around 38 days to process all 13 judged parts on a single GPU. The workload can be split across multiple GPUs by z-range.

I've tested the program on both Windows and Linux.

## How well does it work?

I measured how much manually annotated ink the program could recover while keeping the false positive rate on annotated blank areas at 5%.

For comparison, I also ran the same ink model directly on a separately traced sheet. The ranges in brackets are 95% intervals.

| Scroll | My pipeline | Ink model on a traced sheet |
|---|---:|---:|
| PHerc. 0846B | 59.5% (43–76%) | 90.9% (83–96%) |
| PHerc. 1447, below the judged part | 30.3% (15–47%) | 33.1% (19–50%) |

What I find interesting here is that the bottleneck seems to be different for each scroll. On 0846B, there's clearly room to improve the sheet detection and surface reconstruction. On 1447, even with a separately traced sheet, the ink model struggles.

## Checking for false ink

One thing I wanted to check was whether the program was actually picking up ink or just responding to other patterns in the papyrus.

In this section, "dark" means an ink probability of at least 0.5. The table above uses a stricter cut-off on each scroll, the one that gives 5% false positives, so the numbers aren't directly comparable.

**Reading the sheets backwards**

I reversed the order of the input layers to see what would happen when reading the back of the papyrus instead.

On PHerc. 0846B, the results were encouraging. About 92% of the annotated ink appeared dark when reading from the correct side, compared with 15% when reading backwards.

PHerc. 1447 was a different story: 32% versus 21%. Even the annotated blank areas became darker when reading backwards, going from 6% to 21%.

Because of that, I'm less confident about the ink detected on 1447.

**Blank areas**

When reading from the correct side, the program also detected ink in 21% of the annotated blank areas on PHerc. 0846B and 6% on PHerc. 1447.

One important detail is that I gave the program the correct written side for every crop in these tests of false ink, taken from the traced sheet. During normal processing, the program has to figure that out on its own, as it did for the table above, and the results are somewhat worse.

I also haven't tested it on a sheet known to have no writing or processed the entire judged part of any scroll yet.

## Things that still need work

- The program sometimes loses or misplaces sheets when they're pressed together or sharply folded.
- Extending surfaces across a crop helps recover more ink, but it can also introduce false positives.
- Some crops are still being read from the wrong side of the papyrus.
- Around 1–2% of the detected ink reached neighbouring sheets in my tests on PHerc. 0358 and 0211.

## How to run it

```bash
python -m pip install -r requirements.txt
python fetch_weights.py
python predict.py volume --zarr <scan> --umbilicus umbilicus/<scroll>.json --z0 <start> --out out.zarr --device cuda --workers 3
```

The output is an OME-Zarr volume containing ink probabilities represented as values from 0 to 255.

If the process stops, you can run the same command again and it'll pick up where it left off.

The `README.md` includes the scan and starting slice for each judged scroll, along with instructions for Windows, troubleshooting and splitting the workload across GPUs.

This work uses DINO Materials from Meta (DINOv3).
