# FaceMoE on SCface

Face identification with the original FaceMoE backbone: classifier warm-up,
partial fine-tuning, gallery/probe evaluation, and inference.

## Layout

```text
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── .dockerignore
├── backbones/              # Original FaceMoE model code and license
├── configs/
│   ├── warmup.py           # Stage 1 settings
│   └── finetune.py         # Stage 2 settings
├── preprocess.py           # Downloads, alignment, resizing, dataset split
├── train.py                # Classifier warm-up and partial fine-tuning
├── evaluate.py             # Rank-1, Rank-5, distance results, efficiency
├── inference.py            # Recognize a probe against gallery images
├── data/                   # Local dataset; ignored by Git
├── weights/                # Local checkpoints; ignored by Git
├── results/
│   ├── figures_generation/
│   │   └── preprocess_generate_figure.py # Table figure with real examples
│   ├── preprocess/         # Preprocessing figure and PowerPoint slide
│   ├── results.csv         # Individual seeds and mean/std
│   └── failure_cases/      # Probe | correct gallery | predicted gallery
└── docker/                 # Optional Docker setup
    ├── Dockerfile
    └── compose.yaml
```

Run commands from the repository root. Python scripts are the default workflow;
Docker is an alternative described below. Settings are plain dictionaries in
`configs/`; there is no configuration framework or test suite.

## Local setup

Use Python 3.10-3.12. For Windows PowerShell with an NVIDIA GPU:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

On Linux, use `python3.10 -m venv .venv` and `source .venv/bin/activate`, then the
same pip commands. Training, evaluation, and inference default to CUDA. Pass
`--device cpu` to use the CPU; this large model will be much slower.

## Download and preprocess

```powershell
python preprocess.py --download weights
python preprocess.py --download data
python preprocess.py
```

Skip downloads when the files already exist. Interrupted downloads automatically
retry and resume; if all retries fail, run the same command again. Partial files
are kept with a `.part` suffix until the download completes. Download links:

- [TinyFace pretrained checkpoint](https://huggingface.co/kartiknarayan/FaceMoE/resolve/17296be68de1cba76da667cb3a158494c780edb8/swin4m_exp_3_k_2_tinyface_full/model.pt): save as `weights/model.pt` (about 1.86 GB).
- [SCface dataset, version 1](https://www.kaggle.com/api/v1/datasets/download/yazkarajih/scface?datasetVersionNumber=1): extract under `data/` (about 1.55 GB).

Expected source files:

```text
data/SCface_database/
├── all.txt
├── mugshot_frontal_cropped_all/
└── surveillance_cameras_all/
weights/model.pt
```

`preprocess.py` uses the two eye centers in `all.txt` to align faces directly to
120 x 120 with bicubic interpolation. Coordinates match the **cropped** frontal
mugshots. The nose and mouth-center annotations are unused. Prepared images are
lossless PNGs in `data/aligned/<split>/<subject>/`. Model inputs use RGB values
normalized to [-1, 1].

Generate a table-style figure with actual gallery/probe examples at each
preprocessing step (excluding downloads):

```powershell
python results/figures_generation/preprocess_generate_figure.py
```

The PNG (300 dpi) and SVG contain only the table in a 16:9 landscape layout,
without a surrounding title or footer, and are saved under `results/preprocess/`.
Alignment rows show the fixed eye targets, each image's rotation and scale,
translation with the output window marked, and the final bicubic crop. These
views explain the single warp used by preprocessing. Use
`--subject 44 --camera 3` to select a different identity
and visible-light camera. On Windows with Microsoft PowerPoint installed, run
`python results/figures_generation/preprocess_generate_figure.py --pptx` to also create a single-slide
`results/preprocess/preprocess_pipeline.pptx` with the figure fitted to the slide.

The subject-disjoint [Bob/Idiap protocol](https://github.com/bioidiap/bob.db.scface/blob/master/bob/db/scface/create.py)
defines these partitions:

| Split | Identities | Images | Purpose |
|---|---|---:|---|
| World | 001-043 | 688 | Training only |
| Dev | 044-087 | 704 | Checkpoint selection |
| Test | 088-130 | 688 | Final evaluation |

Each identity has one frontal gallery image and 15 probes: cameras 1-5 at three
distances. Distance IDs are 1 = 4.20 m, 2 = 2.60 m, 3 = 1.00 m. Infrared cameras
and rotated mugshots are excluded. Preprocessing assigns the fixed identity
partitions; it does not randomly split images. Use `--split world`, `--split dev`,
or `--split test` to prepare one partition.

For the direct-resize ablation:

```powershell
python preprocess.py --unaligned --output data/unaligned
python evaluate.py --data data/unaligned --experiment unaligned --split dev
```

## Train

```powershell
python train.py --stage warmup --seed 0
python train.py --stage finetune --seed 0
```

Stage 1 freezes the backbone, including its BatchNorm statistics and dropout,
and trains a bias-free 512-to-43 CosFace classifier on World. Defaults: 10 epochs,
batch size 16, classifier LR 1e-3, AdamW weight decay 0.1, scale 64, margin 0.4.
It saves `weights/warmup/seed_0/checkpoint.pt`.

Stage 2 starts from the matching seed's warm-up checkpoint. It trains the last
Swin stage (`layers[-1]`), final normalization, embedding head, and classifier;
earlier backbone layers stay frozen. BatchNorm running statistics remain fixed.
Defaults: 20 epochs, batch size 8, backbone LR 1e-5, classifier LR 1e-4. The loss
adds the backbone's router auxiliary loss to CosFace cross-entropy. These are
initial partial fine-tuning settings, not claimed optimized results.

Both stages use two epochs of linear LR warm-up followed by linear decay. Edit
the two config files to change settings. Stage 2 evaluates Dev after each epoch
and saves the first checkpoint with the highest Dev Rank-1 to
`weights/finetune/seed_0/best.pt`. Test images are never used for training or
checkpoint selection. Configurations and epoch logs go to
`results/<stage>/seed_<seed>/`.

For three runs, repeat both commands with seeds 0, 1, and 2. `--checkpoint PATH`
overrides initialization, including for an existing Stage 1 checkpoint. Match
the seed and World class mapping when continuing into Stage 2. Saved checkpoints
contain backbone/classifier weights and run metadata; they initialize the next
stage rather than resume an interrupted optimizer.

## Evaluate

```powershell
# Pretrained baseline
python evaluate.py --split dev

# Adapted model; stage and seed are read from its checkpoint
python evaluate.py --checkpoint weights/finetune/seed_0/best.pt --split dev

# Final held-out evaluation after settings are fixed
python evaluate.py --checkpoint weights/finetune/seed_0/best.pt --split test
```

Evaluation ranks normalized probe and gallery embeddings by cosine similarity.
It reports Rank-1 and Rank-5 overall and for each distance. It accepts the
original backbone state dictionary and training checkpoints containing
`state_dict_backbone`. The World classifier is unused during identification.

Outputs:

- `results/results.csv`: one row per seed and distance, plus mean/std rows for
  seeded experiments. Standard deviation uses the sample definition for two or
  more seeds and is zero for a single seed. Fixed pretrained baselines are
  recorded once without seed summaries. Repeating an experiment/split/seed
  replaces its rows; use `--experiment NAME` for a separate configuration.
- `results/evaluations/<experiment>/<split>/<seed>/`: metrics JSON and all probe
  predictions. Baselines use `fixed` in place of a seed directory.
- `results/failure_cases/<experiment>/<split>/<seed>/`: up to three failed-match
  panels per distance, ordered probe | correct gallery | predicted gallery.

Efficiency includes total parameters, effective active parameters per token
(`shared + 2/3 of expert parameters`), and mean batch-1 forward latency over
20 iterations after five warm-ups. CUDA timing is synchronized. Latency includes
embedding normalization and excludes image preparation, transfer, and matching.
The active parameter figure is a per-token estimate, not FLOPs or a count of
distinct parameters touched across an entire image.

The checked-in results include the pretrained baseline and seed-0 fine-tuned
Test evaluations, their predictions and failure images, and both stages'
training configurations and epoch logs. Everything under `results/` is tracked
except model checkpoint files. Datasets and weights remain local and ignored by
Git.

## Inference

Use an already aligned 120 x 120 probe and a folder containing prepared gallery
faces. For an example with the Dev gallery in PowerShell:

```powershell
New-Item -ItemType Directory -Force data/gallery | Out-Null
Copy-Item data/aligned/dev/*/*_frontal.png data/gallery/
python inference.py --probe data/aligned/dev/044/044_cam1_1.png --gallery data/gallery
```

Add `--checkpoint weights/finetune/seed_0/best.pt` for an adapted model or
`--top-k 1` for only the best match. Gallery folders are searched recursively;
include only gallery faces. Scores are cosine similarities, not probabilities.
This is closed-set ranking without an unknown-person rejection threshold or a
face detector. For custom images, align/crop faces before using them here.

## Optional Docker setup

Use Docker Desktop with the WSL 2 backend and Linux containers on Windows, or
Docker with NVIDIA GPU support on Linux. No local Python installation is needed
for this option. The image provides PyTorch 2.7.1 and CUDA 12.8.

```powershell
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml run --rm facemoe python preprocess.py --download weights
docker compose -f docker/compose.yaml run --rm facemoe python preprocess.py --download data
docker compose -f docker/compose.yaml run --rm facemoe python preprocess.py
docker compose -f docker/compose.yaml run --rm facemoe python train.py --stage warmup --seed 0
docker compose -f docker/compose.yaml run --rm facemoe python train.py --stage finetune --seed 0
docker compose -f docker/compose.yaml run --rm facemoe python evaluate.py --split dev
```

Any Python command above can use this same Compose prefix. The project is mounted
at `/workspace`, so data, checkpoints, and outputs persist on the host. The image
uses this repository's `backbones/` directly; it does not clone FaceMoE or depend
on `.vendor/` or a custom `PYTHONPATH`.

## Source and license

`backbones/` is copied unchanged from [FaceMoE](https://github.com/Kartik-3004/FaceMoE)
revision `f0972d487ed4fe20bce701840e4a3ee2da2f4c4e`. The pretrained checkpoint is
pinned to Hugging Face revision `17296be68de1cba76da667cb3a158494c780edb8`.
Checkpoint SHA-256:
`af218f8c5fe78f5c884a4c2ef22276261303797b6aea6f518d83f5e8f5dd6014`.
The original MIT license and copyright notice are retained in `LICENSE` and
`backbones/LICENSE`. Dataset and pretrained-weight terms come from their sources.
