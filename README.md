# FaceMoE on SCface

TinyFace zero-shot identification and three-seed FaceMoE adaptation on SCface. [Technical report](REPORT.md) · [Reproduce](REPRODUCIBILITY.md) · [Design choices](DESIGN_CHOICES.md) · [Build and release](BUILD.md)

## Quick Start Guides

| Method | Description |
| --- | --- |
| [AI Agent](#install-with-your-favorite-ai-agent) | Ask a terminal-capable coding agent to install and launch the demo. |
| [Standalone Binaries](#standalone-binaries) | Download and run the prebuilt app for your OS. |
| [Shell Launchers](#shell-launchers) | Start from source with automatic Python and PyTorch setup. |
| [Manual Setup](#set-up-python) | Set up the Python environment yourself with uv or pip. |
| [Docker](#run-the-cli-in-docker) | Run the CLI in an isolated CPU or CUDA container. |
| [Reproduce Experiments](#prepare-and-run) | Prepare data, train models, and reproduce results. |

## Install with Your Favorite AI Agent

Copy this prompt into a terminal-capable coding agent.

```text
Set up and launch the FaceMoE on SCface browser app on this machine.
The project evaluates TinyFace zero-shot face recognition and three-seed
FaceMoE adaptation on SCface. I want to browse the recorded Dev/Test results
and try inference with the archived partial adaptation checkpoint (seed 2).

Use the README at https://github.com/Riyadh-kh/COSC635-Project and the
v1.0.0 release. Detect my OS and architecture. For a demo on a supported
platform, use the standalone app for my OS. For CUDA on a supported NVIDIA
machine or to run the experiment scripts, use the source setup in the README
with the CPU or cu128 environment as appropriate. Keep tracked source and lock
files intact. Use the checksum manifest for the release downloads.

Set up partial_seed_2_best.pt at the documented path for the prebuilt app
or source run. Verify its SHA-256:
59478861ab2f3ca5503d24e599eef773599d229ab44bdf2278110c58334eeae2
You can also use --download-default to let the app download and verify it.
If the checkpoint is unavailable, tell me and start the app so I can browse
Results Explorer. Tell me the local URL once the app is running.

Use my authorized copy of SCface only if I ask for live SCface inference.
Results Explorer works without SCface or a checkpoint. Custom Face Lab
needs a checkpoint and my photos.
```

## Standalone Binaries

Download the archive for your OS from the [v1.0.0 release](https://github.com/Riyadh-kh/COSC635-Project/releases/tag/v1.0.0) and extract it in full. The apps bundle Python and PyTorch.

| OS | Download |
| --- | --- |
| Mac (Apple silicon) | [CPU / MPS](https://github.com/Riyadh-kh/COSC635-Project/releases/download/v1.0.0/FaceMoE-macos-arm64.zip) |
| Windows (x64) | [CPU](https://github.com/Riyadh-kh/COSC635-Project/releases/download/v1.0.0/FaceMoE-windows-x64-cpu.zip) |
| Linux (Ubuntu x64) | [CPU](https://github.com/Riyadh-kh/COSC635-Project/releases/download/v1.0.0/FaceMoE-linux-x64-cpu.tar.gz) |

## Shell Launchers

Clone the repository or extract [`FaceMoE-latest-source.zip`](https://github.com/Riyadh-kh/COSC635-Project/releases/download/v1.0.0/FaceMoE-latest-source.zip). Open a terminal in the source folder that contains `app/`, then run the command for your OS.

| OS | Command |
| --- | --- |
| Windows (PowerShell) | `.\app\run.bat --download-default` |
| macOS or Linux (Bash) | `bash app/run.sh --download-default` |

The launcher installs uv and Python 3.12 as needed, sets up the locked PyTorch environment, and opens the local browser app. On Windows and Linux, it selects CUDA 12.8 when `nvidia-smi` works. Apple silicon can use MPS when available. The `--download-default` flag downloads and verifies the adapted checkpoint before launch. Run the launcher without that flag to open the app and browse the recorded results first.

### Adapted checkpoint

| Download | Size |
| --- | ---: |
| [`partial_seed_2_best.pt`](https://github.com/Riyadh-kh/COSC635-Project/releases/download/v1.0.0/partial_seed_2_best.pt) | 1.73 GiB |

Open a terminal in the folder **containing** the extracted `FaceMoE/` folder or `FaceMoE.app`, then run the command for your OS.

| OS | Command |
| --- | --- |
| Mac (Terminal) | `./FaceMoE.app/Contents/MacOS/FaceMoE` |
| Windows (PowerShell) | `.\FaceMoE\FaceMoE.exe` |
| Linux (Bash) | `./FaceMoE/FaceMoE` |

The app opens in your browser at `http://127.0.0.1:7860` by default. In **Models & Setup**, choose **SCface Partial · Seed 2** to download and verify the checkpoint. You can also append `--download-default` to your launch command to fetch and verify it before the browser opens.

If you downloaded the checkpoint separately, save it as `best.pt` under `FaceMoE/weights/all/partial/seed_2/` in your **home folder**. To place it from a terminal, run the appropriate block from the folder containing `partial_seed_2_best.pt`, then launch the app using the table above.

**Windows (PowerShell)**

```powershell
$weights = Join-Path $HOME 'FaceMoE\weights\all\partial\seed_2'
New-Item -ItemType Directory -Force -Path $weights | Out-Null
Copy-Item -LiteralPath '.\partial_seed_2_best.pt' -Destination (Join-Path $weights 'best.pt')
```

**macOS or Linux (Bash)**

```bash
weights="$HOME/FaceMoE/weights/all/partial/seed_2"
mkdir -p "$weights"
cp ./partial_seed_2_best.pt "$weights/best.pt"
```

Use **Results Explorer** to browse the recorded evaluation before downloading a checkpoint. Select **Stop app** when you're done. The [release page](https://github.com/Riyadh-kh/COSC635-Project/releases/tag/v1.0.0) has SHA-256 checksums for the downloadable files.

| Feature | What you can do |
| --- | --- |
| **Results Explorer** | View recorded Dev/Test metrics, distance breakdowns, seed variability, training curves, failure records and spatial routing maps without a checkpoint. |
| **SCface Inference** | Run top-k identification against a cached prepared gallery, compare adapted and zero-shot models, inspect hard probes and view routes across 22 MoE blocks. |
| **Custom Face Lab** | Place four landmarks on uploaded photos and compare one pair or rank a custom gallery. This works with a checkpoint and your photos, without SCface. |
| **Models & Setup** | Download checkpoints, see available devices and prepare a local SCface copy. |

## Repository structure

| Path | What it does |
| --- | --- |
| `app/`, `inference.py` | Browser app, source launchers and single-probe CLI |
| `preprocess.py`, `train.py`, `evaluate.py` | Download and align data, run experiments, evaluate and report |
| `common.py`, `backbones/`, `configs/experiment.json` | Shared protocol, model and experiment settings |
| `data/`, `weights/`, `results/` | Raw and prepared inputs, checkpoints and experiment outputs |
| `tests/`, `docker/` | Tests and container setup |
| `inference.spec`, `.github/workflows/` | Package desktop downloads and build them on GitHub |
| `pyproject.toml`, `uv.lock`, `requirements*.txt` | Locked dependencies and pip exports |

## Set up Python

Run from the repository root. Use Python 3.12 and choose **CPU** for general inference or **CUDA 12.8** for the recorded training recipe. The CPU environment also provides MPS on supported Apple silicon Macs.

**Option A — uv.** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run one of these. Sync creates `.venv` automatically.

```bash
uv sync --locked --extra cpu
```

```bash
uv sync --locked --extra cu128
```

**Option B — pip.** With Python 3.12 installed, create `.venv`.

```bash
python -m venv .venv
```

**Activate for either option.** On macOS or Linux use `source .venv/bin/activate`. On Windows PowerShell use `.\.venv\Scripts\Activate.ps1`. In Command Prompt use `.venv\Scripts\activate.bat`.

**Pip users only.** After activation, install the runtime you chose.

| Runtime | Command |
| --- | --- |
| CPU or Apple silicon | `python -m pip install -r requirements.txt` |
| NVIDIA CUDA 12.8 | `python -m pip install -r requirements-cu128.txt` |

From the activated environment, run `python app/server.py` to open the app. Run `python app/server.py --download-default` to download and verify the adapted checkpoint before opening the app.

## Prepare and run

Download SCface and TinyFace, then align the data. If Kaggle requires sign-in, see [dataset access](REPRODUCIBILITY.md#inputs-and-preparation).

```bash
python preprocess.py --download data
python preprocess.py --download tinyface
python preprocess.py
```

Run one probe against the Development gallery. The result goes to `results/inference.json`.

```bash
python inference.py --device cpu --probe dev/probe/044_cam1_1.png --gallery-split dev
```

With the CUDA environment active, run the complete experiment. Run final Test evaluation after fixing the recipe on Development.

```bash
python train.py --stage all --device cuda:0
python evaluate.py --final --device cuda:0
```

Results and checkpoints go to `results/primary/` and `weights/primary/`. To resume training, repeat its command with `--resume`. The [recorded Development](results/all/report_dev.md) and [Test](results/all/report.md) reports are included. See [Reproduce](REPRODUCIBILITY.md) for the hardware, exact settings and optional comparisons.

<details>
<summary>Run stages individually</summary>

After preparation, run the baseline, train the classifier, adapt the backbone and inspect the selected model on Development.

```bash
python evaluate.py --split dev --device cuda:0 --output results/manual/zero_shot
python train.py --stage warmup --seed 0 --device cuda:0 --results results/manual --weights weights/manual
python train.py --stage partial --seed 0 --device cuda:0 --results results/manual --weights weights/manual
python evaluate.py --split dev --device cuda:0 --checkpoint weights/manual/partial/seed_0/best.pt --output results/manual/partial_seed_0
```

Repeat both training commands with seeds `1` and `2` for individual runs. Use `--stage all` with fresh output paths for the complete suite manifest and final Test report.

</details>

## Run the CLI in Docker

Docker Compose 2.30 or later mounts this checkout, so data, checkpoints and results persist on your host. Pick a service and run the same `python` commands inside its shell. The image sets up the environment.

```bash
docker compose -f docker/compose.yaml build facemoe
docker compose -f docker/compose.yaml run --rm facemoe sh
```

For CUDA use [NVIDIA container GPU support](https://docs.docker.com/compose/how-tos/gpu-support/).

```bash
docker compose -f docker/compose.yaml --profile cuda build facemoe-cuda
docker compose -f docker/compose.yaml --profile cuda run --rm facemoe-cuda sh
```

## Maintain the pip requirements

After changing `pyproject.toml`, update the lock and export the three pip files with uv. Review the diff and commit the lock and exports together.

```bash
uv lock
uv export --locked --no-default-groups --extra cpu --no-emit-project --no-hashes --no-annotate --emit-index-url --output-file requirements.txt
uv export --locked --no-default-groups --extra cu128 --no-emit-project --no-hashes --no-annotate --emit-index-url --output-file requirements-cu128.txt
uv export --locked --no-default-groups --only-group build --no-emit-project --no-hashes --no-annotate --output-file requirements-build.txt
```

If the export includes the CUDA index in `requirements.txt`, remove that `--extra-index-url` line from the CPU file. Keep the CPU index. [uv export reference](https://docs.astral.sh/uv/reference/cli/#uv-export)
