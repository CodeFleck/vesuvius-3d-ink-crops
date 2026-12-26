# Weights

Run `python fetch_weights.py` in the folder above: it downloads the two public files and checks all three. Only our own file
(the page-finder head) is bundled. To place the files by hand, put each at the path `config.json` names (or edit the paths).
The SHA-256 values are those of the files this entry was tested with.

| role | path expected by `config.json` | source | size (bytes) | sha256 |
|---|---|---|---:|---|
| page-finder body (frozen DINOVOL) | `weights/dinovol_8um_ps192_102126/teacher_step_640000.pt` | Hugging Face `scrollprize/dinovol_8um_ps192_102126`, file `teacher_step_640000.pt` (https://huggingface.co/scrollprize/dinovol_8um_ps192_102126) | 642926527 | `2354c493f050070e17ea0cda5cd3c1a6ebdde19a70a9c28bc9d368b80faabb86` |
| page-finder head (ours) | `weights/student2_frozen_s0_last.pt` | trained by us with `training/train_head.py`: 2400 steps, seed 0, frozen body, checkpoint key `head`; training data in `TRAINING_DATA.md`; licence CC BY-NC 4.0 | 8280431 | `cc7ef1db461f4094f08ece0cd8d5f99e9a4067bf9ebbcd77fb34dbf70fe5595b` |
| reader (Studio) | `weights/studio-softloss-20261023-ema.safetensors` | GitHub release `priyankaranke/vesuvius-studio-multiscroll-cpt`, tag `studio-softloss-20261023`, asset `studio-softloss-20261023-ema.safetensors`; model card https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023 | 893443724 | `96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90` |

The DINOVOL and Studio network code used to read these files is in `p3d_entry/vendor/`; see
`LICENSES.md` for the licences: Studio weights CC BY-NC 4.0; for the DINOVOL file its source states none. Our head was trained starting
from the dense head inside the DINOVOL file. `teacher_step_640000.pt` is loaded with
`torch.load(..., weights_only=True)`; the reader file is read tensor by tensor from its safetensors
header.
