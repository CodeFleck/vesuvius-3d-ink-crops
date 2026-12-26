# Centre files

One file for each scroll, in full-resolution voxels of the scan named under `metadata.volume`, in the organisers' format. They are an input
of the program, like the scan. Any other file in this format can be used instead.

They are public files, unchanged except where a stray point is named; we picked one per scroll by comparing the public files with each
other and with the papyrus fibres (not for PHerc1218, where we took this one as it is). For PHerc0826 we computed the line ourselves, from public sheet meshes.

| file | source | licence | changed |
|---|---|---|---|
| `PHerc0125.json` | s3://vesuvius-challenge-open-data/PHerc0125/representations/umbilicus/ | CC BY-NC 4.0, Vesuvius Challenge | none |
| `PHerc0191.json` | https://github.com/yupengtang/vesuvius-3d-ink | CC BY-NC 4.0, Yupeng Tang | 2 stray points removed |
| `PHerc0211.json` | s3://vesuvius-challenge-open-data/PHerc0211/representations/umbilicus/ | CC BY-NC 4.0, Vesuvius Challenge | 1 stray point removed |
| `PHerc0257.json` | https://github.com/yupengtang/vesuvius-fl-open-tools | MIT, Yupeng Tang | none |
| `PHerc0268.json` | https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici | MIT, Alexey Drobkov | none |
| `PHerc0358.json` | s3://vesuvius-challenge-open-data/PHerc0358/representations/umbilicus/ | CC BY-NC 4.0, Vesuvius Challenge | none |
| `PHerc0800.json` | s3://vesuvius-challenge-open-data/PHerc0800/representations/umbilicus/ | CC BY-NC 4.0, Vesuvius Challenge | none |
| `PHerc0813.json` | s3://vesuvius-challenge-open-data/PHerc0813/representations/umbilicus/ | CC BY-NC 4.0, Vesuvius Challenge | none |
| `PHerc0826.json` | made by us from the HerculeX sheet meshes (https://huggingface.co/datasets/broekzak/herculex_sheets) | CC BY-NC 4.0; meshes by broekzak, CC BY-NC 4.0 | none |
| `PHerc1203.json` | s3://vesuvius-challenge-open-data/PHerc1203/representations/umbilicus/ | CC BY-NC 4.0, Vesuvius Challenge | none |
| `PHerc1218.json` | https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici | MIT, Alexey Drobkov | none |
| `PHerc1447.json` | https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici | MIT, Alexey Drobkov | 1 stray point removed |
| `PHerc1545.json` | https://github.com/yupengtang/vesuvius-fl-open-tools | MIT, Yupeng Tang | none |

The MIT licence, for the files marked so (Copyright (c) 2026 Yupeng Tang; Copyright (c) 2026 Alexey Drobkov):

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
