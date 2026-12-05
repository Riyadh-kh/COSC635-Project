# FaceMoE on SCface

TinyFace zero-shot identification, classifier warm-up and subject-disjoint
adaptation on SCface. The default experiment follows the assignment, including
three seeds, Development selection, distance metrics and a separate final Test suite.

## Quick Start: Install with Your Favorite AI Agent

Want the fastest zero-friction setup on **macOS, Windows, or Ubuntu**? Copy and
paste the prompt below into **Claude Code, Cursor, Codex, Antigravity, GitHub
Copilot**, or any terminal-capable AI coding agent:

```text
Set up and launch the FaceMoE on SCface inference & results GUI on my machine
from https://github.com/Riyadh-kh/COSC635-Project.git (if we are not already
inside this repository, clone it first and cd into it).

Follow these exact rules:
1. Do NOT edit source files, pyproject.toml, or uv.lock.
2. Detect my OS (macOS, Windows, or Ubuntu/Linux) and check whether an NVIDIA
   GPU is available (`nvidia-smi`).
3. Ensure `uv` is installed (install it with the official Astral installer if
   missing — no admin/sudo needed), install Python 3.12 (`uv python install 3.12`),
   and sync the locked environment:
   - Use `uv sync --locked --extra cu128` on Windows/Linux with an NVIDIA GPU.
   - Use `uv sync --locked --extra cpu` on macOS (Apple Silicon MPS is used
     automatically at runtime) or any machine without an NVIDIA GPU.
4. Download the adapted best checkpoint from the GitHub Latest Release to
   `weights/all/partial/seed_2/best.pt` and verify its SHA-256 equals
   `59478861ab2f3ca5503d24e599eef773599d229ab44bdf2278110c58334eeae2`:
   URL: https://github.com/Riyadh-kh/COSC635-Project/releases/latest/download/partial_seed_2_best.pt
   (You can also pass `--download-default` to `app/server.py` to download and
   verify it automatically with resume support.)
5. Run the unit tests (`uv run --locked --extra <cpu|cu128> python -m unittest discover -s tests -v`)
   and confirm they pass.
6. Launch the GUI (`uv run --locked --extra <cpu|cu128> python app/server.py`)
   and tell me the local URL (default http://127.0.0.1:7860) once it is up.
7. Do NOT attempt to bypass Kaggle authentication for SCface. Results Explorer
   and Custom Face Lab work immediately without SCface; if I want live SCface
   probe inference too, ask me where `SCface_database` is or help me run
   `python preprocess.py --raw data/SCface_database --output data/prepared`.
```

## Quick Start: Cross-Platform GUI (macOS, Windows, Ubuntu)

No Python or PyTorch pre-installed? The launchers in `app/` automatically
install `uv`, fetch Python 3.12, sync the locked environment (`cu128` on NVIDIA
GPUs, `cpu`/MPS elsewhere), and open the local web GUI at
`http://127.0.0.1:7860`:

- **Windows:** double-click `app\run.bat` or run in PowerShell/CMD:
  ```powershell
  app\run.bat --download-default
  ```
- **macOS (Apple Silicon & Intel):** double-click `app/run.command` in Finder, or run:
  ```bash
  ./app/run.sh --download-default
  ```
- **Ubuntu / Linux:**
  ```bash
  ./app/run.sh --download-default
  ```

Pass `--download-default` on first run to automatically download and SHA-256
verify the best adapted checkpoint (`partial_seed_2_best.pt`, 1.73 GiB,
**99.845% Test Rank-1 / 99.535% at 4.2 m**) from the
[GitHub Latest Release](https://github.com/Riyadh-kh/COSC635-Project/releases/latest),
or download checkpoints on demand inside the GUI's **Models & Setup** tab.

What the GUI provides (zero extra dependencies beyond the locked environment):

- **Results Explorer** *(works immediately, even without PyTorch or weights)*:
  Dev/Test metrics across all models and distances (4.2 m / 2.6 m / 1.0 m),
  three-seed mean ± SD, failure-case panels, training/validation curves, and MoE
  spatial routing maps from `results/all/`.
- **SCface Inference**: live Top-K closed-set ranking with cached gallery
  embeddings (single forward pass per probe), side-by-side Adapted vs Zero-Shot
  comparison, hard-case quick-picker, and live 22-block MoE expert routing.
- **Custom Face Lab** *(works without SCface)*: upload custom photos for 1:1
  verification or 1:N identification with an interactive 4-landmark
  click-to-align canvas using the exact similarity warp from `preprocess.py`.
- **Models & Setup**: resumable, SHA-256-verified downloads for adapted weights
  (GitHub Latest Release) and public baselines (TinyFace / BRIAR from Hugging Face).

## Repository

```text
app/                   Cross-platform web GUI (server.py, index.html) & OS launchers
preprocess.py          Downloads, four-landmark alignment, checkpoint conversion
train.py               Individual stages and the complete experiment
evaluate.py            Identification, final suite, benchmarking and reports
inference.py           One aligned probe against a gallery
common.py              Shared protocol, checkpoint, data and reproducibility rules
backbones/             Checkpoint-compatible FaceMoE and its upstream license
configs/experiment.json
data/                  Raw and prepared SCface, excluded from Git
weights/               Downloaded and trained checkpoints, excluded from Git
results/               Configurations, logs, predictions, reports and plots
tests/                 Protocol, integrity, and GUI server unit tests
docker/
pyproject.toml
uv.lock
.python-version
requirements.txt       CPU compatibility export
ASSUMPTIONS.md         Compact independent choices, reasons and references
METHOD.md              Development provenance; optional before publication
LICENSE
```

`common.py` avoids four copies of the same data and checkpoint rules. There is
no extra application package, CLI wrapper, patch folder or audit folder.
Hatchling was removed: this is a script repository, so uv manages dependencies
with `package = false`; it does not build or install the project itself.

## 1  Install

Use Python 3.12 and uv. Run every command from this repository's root.

```bash
uv python install 3.12
uv sync --locked --extra cu128
```

For CPU inference and the test suite, use `uv sync --locked --extra cpu`
instead. `uv sync --locked` alone installs only NumPy and Pillow for preparation
and reporting. The CPU and CUDA extras are mutually exclusive.

Activate the environment on Linux/macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

After activation, use ordinary `python` commands below. Alternatively, prefix
each command with `uv run --locked --extra cu128`.

The CUDA wheel supplies its runtime libraries; install a compatible NVIDIA
driver on the host. No MXNet, DALI, Apex, timm, CUDA compiler or custom fused
extension is required. CPU execution cannot reproduce the specified AMP stage.

The backbone has about 464 million parameters. The default partial policy
trains about 414 million of them: FP32 parameters, trainable gradients and
AdamW moments alone require roughly 6.36 GiB before activations and CUDA
overhead. Available GPU memory must cover the complete run; no minimum-VRAM
claim has been validated here. Record the actual runtime environment and peak
memory, which the training outputs collect.

`requirements.txt` is a CPU-only compatibility export of the lock. For pip:

```bash
python -m pip install -r requirements.txt
```

Use the CUDA uv extra for the primary training experiment. The lock pins the
dependency versions; changing the environment requires a new recorded experiment.

## 2  Obtain the inputs

Download the fixed TinyFace checkpoint and SCface version 1:

```bash
python preprocess.py --download tinyface
python preprocess.py --download data
```

Downloads retain `.part` files and resume when supported. TinyFace uses the
immutable Hugging Face revision in `preprocess.py` and checks the expected
SHA-256 recorded in the source project. Download metadata records the URL and
actual file hash. Existing files are accepted only if the expected hash matches.

If Kaggle requires authentication, obtain the ZIP manually from the
[dataset page](https://www.kaggle.com/datasets/yazkarajih/scface) and extract it.
Existing checkpoints can be placed at the path below or supplied with
`--checkpoint`.

```text
weights/tinyface/model.pt
data/SCface_database/
    mugshot_frontal_cropped_all/
    surveillance_cameras_all/
    all.txt
    mugshot_frontal_cropped.txt       if provided
    distance1_cam1.txt ...           if provided
```

The alternative `surveillance_cameras_distance_1/cam_1/` layout is also supported
for all three distances and cameras 1–5. Subset annotation files are preferred
when available and cross-checked against `all.txt`; otherwise `all.txt` is used.

Checkpoints are deliberately not included in this source archive. The initial
model alone is about 1.86 GB. Adaptation also saves full `best.pt` and resumable
`last.pt` files under `weights/`; allow substantial disk space, including an
extra temporary copy during atomic checkpoint replacement.

## 3  Prepare and inspect

```bash
python preprocess.py --raw data/SCface_database --output data/prepared
```

This selects 2,080 visible images from the 4,160-image database and writes:

| Partition | Subjects | Images | Layout and use |
| --- | --- | ---: | --- |
| World | 001–043 | 688 | `world/subjectID/`, ImageFolder training only |
| Development | 044–087 | 704 | `dev/gallery/`, `dev/probe/`, model selection |
| Test | 088–130 | 688 | `test/gallery/`, `test/probe/`, final evaluation |

Each person contributes one frontal and 15 visible probes: cameras 1–5 at
distances 1 = 4.2 m, 2 = 2.6 m and 3 = 1.0 m. Dev has 44 gallery images and
660 probes; Test has 43 gallery images and 645 probes.

The four-landmark similarity fit uses eyes, nose and mouth center, with an
ArcFace-derived target scaled from 112 to 120. It uses a single Pillow bilinear
warp, black padding and RGB PNGs. Exact settings live in the configuration;
pre-existing metrics from another sampling implementation do not transfer.

Inspect `data/prepared/preview/`, which covers predetermined World/Dev subjects,
all cameras and distances. The source annotation origin is explicitly treated
as zero-based; this is a working assumption, not a verified SCface standard.
Resolve annotation-frame errors before training. Preparation records hashes,
landmark residuals, outside landmarks and settings in `manifest.csv` and
`preparation.json`. It refuses to overwrite an existing preparation.

## 4  Run the primary experiment

First run the regression checks in the installed environment:

```bash
python -m unittest discover -s tests -v
```

Then run Stage 0 on Development, all three classifier warm-ups, all three
partial adaptations, Dev-selected evaluations and matched benchmarks:

```bash
python train.py --stage all --checkpoint weights/tinyface/model.pt --results results/primary --weights weights/primary
```

The command uses `configs/experiment.json`. Before warm-up it performs the
memory preflight below. Every training, evaluation and timing job runs in a
fresh Python process so completed GPU models/optimizers cannot accumulate
across seeds. Activation checkpointing is enabled for partial/full adaptation;
it trades recomputation time for fewer saved activations, without changing
the trainable mask, batch size or stored checkpoint tensor layout.

To prepare missing data in the same
process, append `--raw data/SCface_database`. To continue after interruption,
repeat the same command with `--resume`. Resumption occurs at an epoch boundary;
data bytes, configuration, initialization, code and runtime must match. Complete
evaluations are reused only when their identities and saved artifacts match.

| Stage | Epochs | LR warm-up | Peak LR | Batch | Precision |
| --- | ---: | ---: | ---: | ---: | --- |
| Classifier warm-up | 10 | 2 epochs | 1e-3 | 16 | FP32 |
| Partial fine-tuning | 15 | 1 epoch | 1e-5 | 8 | FP16 AMP, FP32 router and CosFace |

Both use AdamW and horizontal flips with probability 0.5. Stage 2 uses
polynomial decay with power 1, gradient norm clipping at 5 and the inherited
router auxiliary multiplier 10. The classifier uses scale 64 and margin 0.4.
The backbone stays in evaluation mode during Stage 1. In Stage 2, all MoE
experts/routers, normalization affine parameters, the final Swin stage and the
embedding head train. BatchNorm running statistics stay fixed. Checkpoint
selection uses overall Dev Rank-1, earliest exact tie. Stage 1 itself is not a
separate model for identification of unseen people.

Warm up separately for seeds 0, 1 and 2: each seed starts with a fresh CosFace
head, its own shuffled batches and flips, and then its matching fine-tuning
run. This interprets "repeat adaptation with three random seeds" as repeating
the complete two-stage adaptation. A single shared warm-up would instead
measure variation conditional on one classifier. The optional full branch
shares its seed's warmed classifier with the partial branch for a paired
initialization. Zero-shot inference has no classifier warm-up.

After all settings and optional comparisons are fixed, run the final action:

```bash
python evaluate.py --final --results results/primary --prepared data/prepared
```

This evaluates the fixed baseline and each Dev-selected adapted checkpoint
once, reusing completed matching evaluations if repeated. It writes the final
`report.md`, predictions, embeddings, routing, failures and SVG training plots.
It never trains on Test or selects a checkpoint using Test results.

### Validation curves, including an unfinished run

Development is the validation set. Every new training epoch records
`dev_rank1_percent`, `dev_rank5_percent` and `dev_retrieval_loss` alongside
training total loss, CosFace loss, router auxiliary loss and World classifier
accuracy in `results/primary/runs/STAGE/seed_N/training.csv`.

```bash
python evaluate.py --curves --results results/primary
```

Open `results/primary/curves.html`. Individual SVGs are in
`results/primary/plots/`. Rerun this command and refresh the page for a new
snapshot; it works after the first epoch, before training completes, without
loading weights or reading Test images. An unfinished last CSV line is ignored.
Use `--output results/progress_snapshot` to save the page/plots elsewhere.

Validation loss is the mean negative log softmax probability of the correct
Development gallery identity, using cosine similarities divided by the fixed
temperature in `validation.retrieval_temperature` (default 0.1). No CosFace
margin is applied. It is a diagnostic retrieval loss, not the World CosFace
training objective; compare their trends separately. Validation accuracy is
gallery–probe Rank-1/Rank-5, whereas training accuracy is World classification.
Selection still uses Dev Rank-1, earliest exact tie.

Stage 1 freezes the embedding model, so its Dev metrics are measured once and
repeated across epochs. The diagnostic pass preserves training RNG state.
Partial/full training measures Dev after each epoch, in evaluation mode with
no gradient updates and no training augmentation.

The previous release already logged Dev Rank-1/Rank-5 for partial/full
fine-tuning. Its logs can be plotted with `--curves`, but missing historical
losses cannot be recovered from CSVs. See "Cumulative update and restart"
below before replacing files. Changed code/configuration cannot directly
resume an old adaptation run; completed original warm-ups have an explicit
verified import path.

For an already fixed plan, `--final-test` on `train.py --stage all` performs
this final action automatically after every Development selection.

## 5  Include the optional comparisons

Prefer declaring optional branches before the final Test suite. Download BRIAR:

```bash
python preprocess.py --download briar
```

Run a fresh suite containing the primary comparison, full fine-tuning and
BRIAR zero-shot:

```bash
python train.py --stage all --include-full --briar-checkpoint weights/briar/model.pt --results results/with_optional --weights weights/with_optional
python evaluate.py --final --results results/with_optional
```

Full fine-tuning starts from each seed's matching Stage 1 handoff, trains for
five epochs at LR 5e-6 with batch 8, AMP and one warm-up epoch, and selects on
Dev. BRIAR is a fixed zero-shot baseline. Both are secondary analyses. The
five-versus-fifteen-epoch comparison does not isolate trainable scope alone.

If you have already examined the primary Test results, describe subsequently
added comparisons as later secondary analyses. A new output directory does
not make the same subjects unseen again.

## Individual commands and inference

```bash
python evaluate.py --checkpoint weights/tinyface/model.pt --split dev --output results/manual/zero_shot
python train.py --stage warmup --seed 0 --results results/manual --weights weights/manual
python train.py --stage partial --seed 0 --results results/manual --weights weights/manual
python evaluate.py --checkpoint weights/manual/partial/seed_0/best.pt --split dev --output results/manual/partial_seed_0
python evaluate.py --benchmark --checkpoint weights/manual/partial/seed_0/best.pt --output results/manual/benchmark.json
```

Repeat the two individual training commands for seeds 1 and 2 if using the
manual route. The complete route assembles the frozen final suite and report
automatically; use it for the submitted experiment.

One reproducible identification command after preparation and download:

```bash
python inference.py --checkpoint weights/tinyface/model.pt --prepared data/prepared --probe dev/probe/044_cam1_1.png --gallery-split dev
```

For an adapted model, replace the checkpoint with
`weights/primary/partial/seed_0/best.pt`. For a custom folder of aligned gallery
faces, use `--gallery PATH` instead of `--gallery-split`. Filenames begin with
the identity and contain one gallery image per identity. Add `--top-k 1` for
the nearest match. The output contains cosine scores, not calibrated
probabilities. This is closed-set ranking without a detector or an unknown
identity rejection threshold. Custom inputs must already be aligned to 120×120.

Raw `model.pt` backbone dictionaries load directly. Optional conversion:

```bash
python preprocess.py --convert-checkpoint weights/tinyface/model.pt --output weights/tinyface/checkpoint_gpu_0.pt
```

Conversion wraps unchanged tensors under `state_dict_backbone` and verifies a
tensor fingerprint. It does not create a trained classifier or optimizer state.
Stage 1 handoffs store a small classifier and a hash-checked relative reference
to the frozen source backbone. Keep that source file available. Stage 2
`best.pt` files contain their complete backbones and load independently.

## Memory checks and CUDA out of memory

The required broad partial policy trains 414,158,112 backbone parameters.
Its approximate FP32 parameter-memory floor, in bytes, is
`4 * (backbone + classifier) + 12 * (trainable_backbone + classifier)`:
weights, gradients, and AdamW's two moments. This excludes activations,
temporary buffers, small model buffers, allocator fragmentation and CUDA or
display overhead. AMP does not turn FP32 model weights and AdamW moments into
FP16. Token-level top-2 routing does not unload unused experts from VRAM.

Takes around 8718MiB (full training), 7824MiB (partial fine-tune), 2008MiB (warmup/classifier training)

| Available VRAM budget | Required partial policy | Full-model option |
| --- | --- | --- |
| 4 or 6 GiB | Below the 6.36 GiB parameter-memory floor; reject | Below the 6.91 GiB floor; reject |
| 8 GiB | Tight; actual free VRAM, activations and workspace determine fit | Tighter; measured probe required |
| 12 GiB | Measured probe required; capacity is not a guarantee | Measured probe required |

The card's nominal capacity is not its free capacity. The automatic preflight
uses actual free VRAM and the configured 0.5 GiB safety headroom. It checks all
requested stages before classifier warm-up, and writes
`results/primary/memory_preflight.json`. It initializes all trainable AdamW
states at LR zero, exercises two World training batches and an FP32 forward
at the validation batch size, and discards the model. No trained checkpoint
is saved and TinyFace weights are unchanged. Peak allocated/reserved VRAM,
input indices, state count, AMP skips and hardware are saved. A failed or
low-headroom check stops the run. Routing can vary across batches, so passing
a short probe cannot guarantee every later peak.

For a standalone measured check, after download and preparation:

```bash
python train.py --preflight --stage partial --output results/memory_check.json
```

To include all stages and the optional full policy:

```bash
python train.py --preflight --include-full --output results/memory_check.json
```

For arithmetic estimates only, including on a CPU environment:

```bash
python train.py --preflight --estimate-only --memory-budget-gib 8 --device cpu
```

Estimates do not load weights or data and never claim a successful GPU test.
The complete experiment always runs its measured check. Individual manual
training commands should be preceded by the standalone check.

If CUDA still reports OOM, the error now preserves the traceback. Inspect
the failing phase, its memory report and `memory_before_model` in the run
configuration. Close unrelated GPU jobs and restart the failed Python process.
GPU jobs are isolated and unused allocator blocks are released; neither
`empty_cache()` nor allocator settings can free tensors still in use.

For fragmentation, set this before launching Python on Linux:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

PowerShell equivalent:

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

This experimental allocator option depends on platform support; remove it if
PyTorch reports it unsupported. It can help fragmented allocations, not the
parameter-memory floor. The setting is recorded with the environment. Keep
`foreach=false`, AMP and activation checkpointing for the default recipe.
If that still fails, use a larger GPU or an explicitly documented alternative.
Reducing batch size cannot remove AdamW's persistent state. Microbatches plus
gradient accumulation also change the batch statistics of this router's
load-balancing loss, so they are not silently substituted for batch 8.
The available `partial_scope=final_stage` is a different secondary experiment,
not the default task interpretation. No automatic batch or scope change occurs.

References: [PyTorch CUDA memory](https://docs.pytorch.org/docs/2.7/notes/cuda.html#memory-management),
[AdamW foreach](https://docs.pytorch.org/docs/2.7/generated/torch.optim.AdamW.html),
and [activation checkpointing](https://docs.pytorch.org/docs/2.7/checkpoint.html).

## Cumulative update and restart

This archive includes both the validation update and memory fixes; no earlier
update archive is needed. Stop the old Python job before replacing source.
Merge this source archive into the existing repository, preserving `data/`,
`weights/`, `results/` and `.venv/`. Those directories contain no experiment
data in the archive, so merging does not require replacing their contents.

Relative to the first combined release, replace `train.py`, `evaluate.py`,
`common.py`, `backbones/swin_moe.py`, `configs/experiment.json`,
`tests/test_pipeline.py`, `README.md` and `METHOD.md`; add `ASSUMPTIONS.md`.
Remove the obsolete `UPDATING.md` if it exists. All instructions now live here.
The remaining source, dependency, Docker and license files can be copied
unchanged from this cumulative archive. No uv resync or data realignment is
needed when your existing locked environment and prepared data already work.

For example, from the existing repository on Linux, using an archive saved
in `~/Downloads/`:

```bash
unzip -o ~/Downloads/facemoe_scface_combined.zip -d ../facemoe_update
cp -a ../facemoe_update/facemoe_scface/. .
rm -f UPDATING.md
```

On Windows, extract elsewhere and merge/replace the listed source files;
preserve existing data, weights, results and environment directories.

Recommended restart after an OOM in the first combined release: keep the old
completed warm-ups and restart every partial fine-tuning seed in new output
directories. The following imports completed warm-ups from the old default
paths, and trains any seed whose completed warm-up does not exist:

```bash
python train.py --stage all --checkpoint weights/tinyface/model.pt --prepared data/prepared --results results/recovered --weights weights/recovered --reuse-warmups weights/primary --warmup-history results/primary
```

Adjust the two old roots if your failed run used other paths. Import is
limited to the first combined release and its validation-only update. It
checks the seed, ten completed epochs, original checkpoint hash, exact
prepared-data identity, World labels, warm-up hyperparameters, architecture,
frozen backbone tensors and classifier shape/dtype. Imported logs retain
their measured training values; their flat Dev metrics reuse the newly
measured identical zero-shot backbone. Original context and environment are
preserved as import provenance. Earlier partially trained backbones and
optimizer states are never imported. If validation fails, restore the matching
files or omit both import flags and train fresh warm-ups.

To start completely fresh, omit `--reuse-warmups` and `--warmup-history` and
still use new empty results/weights roots. Do not use the old adapted `last.pt`
as the TinyFace initialization and do not force old hashes to match.

For the primary and both optional comparisons in one recovered suite:

```bash
python train.py --stage all --include-full --briar-checkpoint weights/briar/model.pt --checkpoint weights/tinyface/model.pt --results results/recovered_optional --weights weights/recovered_optional --reuse-warmups weights/primary --warmup-history results/primary
```

Use a second terminal for progress; run the final command only after all Dev
choices are complete:

```bash
python evaluate.py --curves --results results/recovered
python evaluate.py --final --results results/recovered
```

If the optional full policy fails its memory check, omit `--include-full`
for a primary-only suite in a different empty output directory, or run that
secondary analysis on a larger GPU. A failed full-policy probe does not show
that the primary partial policy is infeasible.

Use `results/recovered_optional` instead for that suite. Keep the same allocator
environment, configuration and code when resuming: repeat the exact new
training command, including import flags if originally used, with `--resume`.
If you change the allocator setting or configuration after a failed check,
use another empty output directory for that changed run.
Completed stages are reused; an unfinished stage restarts from its last saved
epoch. An atomic-save `.tmp` file is not a resume checkpoint.

Nothing must be deleted to restart. Keep `data/`, `weights/tinyface/`, optional
`weights/briar/`, old `weights/primary/warmup/` and matching
`results/primary/runs/warmup/` until import succeeds. To reclaim disk later,
the abandoned run's `weights/primary/partial/`, optional `weights/primary/full/`
and incomplete `.tmp` files can be removed if you no longer need them. Do not
delete the entire `weights/` directory. Old Stage 2 runs are not mixed into the
new three-seed mean. Retain any earlier Test-access history in the report.

## Outputs and reporting

| Location | Contents |
| --- | --- |
| `results/primary/experiment.json` | Fixed configuration, source/data/runtime identities and selected model list |
| `results/primary/configuration.json` | Exact configuration passed to isolated jobs |
| `results/primary/memory_preflight.json` | Memory floors, measured probes, hardware and headroom checks |
| `results/primary/runs/STAGE/seed_N/` | Effective configuration, environment, epoch log and trainable tensor names |
| `weights/primary/STAGE/seed_N/` | Selected checkpoint and resumable last checkpoint |
| `results/primary/dev/MODEL/`, `test/MODEL/` | Metrics, every probe prediction, ordered normalized embeddings, routing and failure panels |
| `results/primary/benchmarks/` | Total/active counts, image expert union, batch-1 latency samples and exact inputs |
| `results/primary/plots/` | SVG losses, World accuracy, LR, Development curves and spatial routing maps |
| `results/primary/curves.html` | Training/validation curves from saved epochs, including unfinished runs |
| `results/primary/report_dev.md` | Development results, for selecting the fixed method |
| `results/primary/report.md` | Final recognition, selection, efficiency, routing and failure summary |

Regenerate reports without checkpoints or new inference:

```bash
python evaluate.py --report --results results/primary
```

Report Rank-1 and Rank-5 overall and per distance, individual seeds, mean and
sample SD. The fixed baseline has no adaptation-seed SD. Latency measures FP32
batch-1 forward plus normalization on declared multi-subject Dev inputs,
excluding decoding, alignment, transfer and matching. Active per-token count,
stored parameters, training parameters and image expert union are distinct.

Small result files are trackable in Git; large embeddings and failure PNGs
are ignored. Submit those outputs and trained checkpoint retrieval links as
separate experiment deliverables. No old repository's accuracy results have
been copied into the new `results/` directory.

## Docker alternative

Docker with NVIDIA container support can replace local uv setup:

```bash
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml run --rm facemoe python preprocess.py --download tinyface
docker compose -f docker/compose.yaml run --rm facemoe python preprocess.py --download data
docker compose -f docker/compose.yaml run --rm facemoe python preprocess.py
docker compose -f docker/compose.yaml run --rm facemoe python train.py --stage all
docker compose -f docker/compose.yaml run --rm facemoe python evaluate.py --final
```

Any optional/manual command above can use the same Compose prefix. The source,
data, weights and results are mounted from the host. The container environment
lives in `/opt/venv`, so a host `.venv` does not replace it. The Python base image
and uv version are declared in `docker/Dockerfile`; record the built image ID
or digest with the experiment if distributing the environment.

The custom backbone is adapted from Kartik-3004/FaceMoE; its original MIT
notice remains in `backbones/LICENSE`. Checkpoints and SCface retain their
separate distribution terms and are not bundled. See
[ASSUMPTIONS.md](ASSUMPTIONS.md) for the independent choices and references.
`METHOD.md` retains development provenance and can be removed before publication.

The build workspace ran the dependency-light regression checks and syntax/
lock checks. PyTorch installation was blocked by HTTP 403, so Torch-specific
checks, public-checkpoint inference, GPU memory probes and Docker execution
were not run here. Run the supplied tests and measured preflight in the locked
environment before reporting successful hardware reproduction. No measured
VRAM reduction or new SCface accuracy is claimed by this source archive.
