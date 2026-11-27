# NIA

Neuro-Inspired Hierarchy-Aware Alignment for visual neural decoding.
The model combines HPCT, HMCL, and PDHC for EEG/MEG-to-image retrieval.

## Installation

Run the commands below from the repository root. The tested environment is
Python 3.12, PyTorch 2.6.0, and CUDA 12.6. For this CUDA build:

```bash
conda create -n nia python=3.12 -y
conda activate nia
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Use the appropriate [PyTorch build](https://pytorch.org/get-started/previous-versions/#v260)
for your GPU driver. `requirements.txt` contains training/testing dependencies;
`preprocess/requirements.txt` adds neural preprocessing, image processing,
and InternViT feature extraction dependencies.

## Data

Prepare the THINGS neural arrays and frozen InternViT-6B-448px-V1-5 features:

| Resource | Download entry | Local input for this repository |
|---|---|---|
| THINGS-EEG2 raw EEG | [OSF: crxs4](https://osf.io/crxs4/) | `raw_eeg/sub-XX/ses-XX/raw_eeg_training.npy` and `raw_eeg_test.npy` |
| THINGS-EEG2 stimulus images | [OSF: y63gw](https://osf.io/y63gw/) | `images/things_eeg/train_images/` and `test_images/` |
| THINGS-MEG recordings and metadata | [OpenNeuro: ds004212 v2.0.1](https://openneuro.org/datasets/ds004212/versions/2.0.1) | `things_meg/raw_meg/sub-XX/preprocessed_PX-epo.fif` and companion FIF files; `things_meg/sourcedata/sample_attributes_P1.csv` |
| THINGS-MEG stimulus images | [OSF: jum2f](https://osf.io/jum2f/files/rdxy2) | `things_meg/image_set/object_images/` |
| Frozen visual encoder | [OpenGVLab/InternViT-6B-448px-V1-5](https://huggingface.co/OpenGVLab/InternViT-6B-448px-V1-5) | `weights/InternViT-6B-448px-V1-5/` |

Use the **raw EEG `.npy` dictionaries** and the **200 Hz preprocessed MEG
FIF epochs**, respectively. For MEG, download the `derivatives/preprocessed/`
files and `sourcedata/sample_attributes_P1.csv` from the selected snapshot.
Keep each participant's `preprocessed_PX-epo.fif`, `-epo-1.fif`, `-epo-2.fif`,
and `-epo-3.fif` together under `raw_meg/sub-XX/` so MNE can read the split
recording. The [dataset authors' page](https://vicco-group.github.io/THINGS-data/)
and [upstream download instructions](https://github.com/feroooooo/NeuroBridge#data-preparation)
provide further dataset details.

After downloading and preprocessing, the training layout is:

```text
data/
├── things_eeg/
│   ├── neural/
│   │   ├── info.json
│   │   ├── sub-01/train.npy
│   │   ├── sub-01/test.npy
│   │   └── ...
│   └── features/
│       ├── D33/{image_train.npy,image_test.npy}
│       ├── D66/{image_train.npy,image_test.npy}
│       └── D100/{image_train.npy,image_test.npy}
└── things_meg/
    ├── neural/...
    └── features/{D20,D40,D60}/...
```

Neural arrays have axes `[concept, image, repetition, sensor, time]`:

| Dataset | Train shape | Test shape |
|---|---|---|
| EEG | (1654, 10, 4, 63, 250) | (200, 1, 80, 63, 250) |
| MEG | (1654, 12, 1, 271, 200) | (200, 1, 12, 271, 200) |

Repetitions are averaged on loading. Already averaged four-dimensional
arrays are also accepted. MEG training uses 12 distinct images per concept.
`info.json` must contain the actual `ch_names` in saved order, `sfreq`
(250 for EEG; 200 for MEG), and `normalization` (`"mvnn"` for EEG;
`"none"` for MEG). The configuration selects sensors by name. EEG inter
requires all 63 sensors.

Visual feature arrays have axes `[concept, image, 3200]`. Their concept and
image order must match the neural arrays. Use float32 prepared arrays.
Generate the configured InternViT depth features using the extractor below.

## Training

| Config | Sensors | Visual depths | Epochs | Batch | LR |
|---|---:|---|---:|---:|---:|
| `eeg_intra.json` | 17 | 33/66/100% | 200 | 1024 | 8e-4 |
| `eeg_inter.json` | 63 | 33/66/100% | 100 | 1024 | 8e-4 |
| `meg_intra.json` | 84 | 20/40/60% | 100 | 64 | 4e-4 |
| `meg_inter.json` | 84 | 20/40/60% | 50 | 64 | 4e-4 |

Train one participant and seed:

```bash
python train.py --config configs/eeg_intra.json --data-root data \
  --subjects 1 --seeds 2026 --device cuda:0
```

Omit `--subjects` and `--seeds` to run all participants and seeds in the
configuration. Inter-subject training leaves the target participant out.
For a short check, add `--epochs 2`.

Outputs are saved to `runs/eeg_intra/separate/seed2026/sub-01/`:
`epochs.csv`, `config.json`, `selected.pt`, `last.pt`, and `metrics.json`.
The default follows the manuscript's separate neural/visual PDHC parameters.
Epoch selection uses the highest test Top-1, retaining the earliest tie;
Top-5 comes from the same epoch. There is no validation split.

Resume an interrupted run from `last.pt` with the original config and output
directory:

```bash
python train.py --config configs/eeg_intra.json --data-root data \
  --subjects 1 --seeds 2026 --device cuda:0 \
  --resume runs/eeg_intra/separate/seed2026/sub-01/last.pt
```

## Testing

```bash
python test.py --checkpoint runs/eeg_intra/separate/seed2026/sub-01/selected.pt \
  --data-root data --device cuda:0 --output test_results.json
```

The checkpoint supplies its model configuration and participant ID. Testing
reports Top-1 and Top-5 retrieval accuracy against the 200-image gallery.
A verified EEG S01 / seed 2026 run reached 93.50% / 99.00% at its selected
epoch (182); the final epoch (200) reached 93.00% / 99.50%. This is a
single-participant result.

## Preparing data from source files

If neural arrays and visual features are already prepared, no additional
dependencies are needed. Otherwise:

```bash
python -m pip install -r preprocess/requirements.txt
hf download OpenGVLab/InternViT-6B-448px-V1-5 --local-dir weights/InternViT-6B-448px-V1-5
python preprocess/eeg.py --raw-data-dir raw_eeg --output-dir data/things_eeg/neural
python preprocess/meg.py --raw-data-dir things_meg \
  --output-meg-dir data/things_meg/neural --output-image-dir data/things_meg/images
python preprocess/extract_features.py --config configs/eeg_intra.json \
  --model weights/InternViT-6B-448px-V1-5 --images images/things_eeg \
  --data-root data --device cuda:0 --trust-remote-code
```

EEG source files follow `sub-XX/ses-XX/raw_eeg_{training,test}.npy`, with
four sessions per participant. EEG uses training-only MVNN and 0 <= t < 1 s.
The MEG script starts from the 200 Hz preprocessed FIF epochs, image set,
and `sourcedata/sample_attributes_P1.csv` described upstream; it adds no
extra z-score normalization. Both scripts support `--subjects 1`.

Image extraction expects `train_images/<concept>/<image>` and
`test_images/<concept>/<image>`, sorted in neural-array order. For MEG,
use `configs/meg_intra.json` and the corresponding image directory. EEG
extracts encoder states 15/30/45 and MEG 9/18/27 from the 45-layer model.

## Acknowledgements

The preprocessing workflow derives from
[NeuroBridge](https://github.com/feroooooo/NeuroBridge). The upstream MIT
copyright notice is retained in `LICENSE`; see `NOTICE` for attribution.
