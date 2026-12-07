# FaceMoE on SCface

TinyFace zero-shot identification and three-seed FaceMoE adaptation on SCface. [Technical report](REPORT.md) · [Reproduce](REPRODUCIBILITY.md) · [Design choices](DESIGN_CHOICES.md) · [Build and release](BUILD.md)

## Quick Start Guides

| Method | Description |
| --- | --- |
| [AI Agent](#quick-start-install-with-your-favorite-ai-agent) | Let an AI coding agent install and launch FaceMoE for you. |
| [Shell Launchers](#quick-start-cross-platform-gui-macos-windows-linux) | Automatic setup and launch on macOS, Windows, and Linux. |
| [Manual Setup](#set-up-python) | Configure the Python environment using uv or pip. |
| [Docker](#run-the-cli-in-docker) | Run in an isolated CPU or CUDA container. |
| [Reproduce Experiments](#prepare-and-run) | Prepare datasets, train models, and reproduce results. |

## Direct Downloads

| Artifact | Platform / Runtime | Download |
| --- | --- | --- |
| FaceMoE GUI | macOS — CPU / MPS | [Download](MAC_CPU_URL) |
| FaceMoE GUI | Windows — CPU | [Download](WINDOWS_CPU_URL) |
| FaceMoE GUI | Windows — NVIDIA CUDA | [Download](WINDOWS_CUDA_URL) |
| FaceMoE GUI | Linux — CPU | [Download](LINUX_CPU_URL) |
| FaceMoE GUI | Linux — NVIDIA CUDA | [Download](LINUX_CUDA_URL) |
| Adapted checkpoint | Partial adaptation — Seed 2 | [Download](CHECKPOINT_URL) |

[All releases](https://github.com/Riyadh-kh/COSC635-Project/releases) · [Build instructions](BUILD.md)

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

## Quick Start: Cross-Platform GUI (macOS, Windows, Linux)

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

Both setups now use `python`. To start the browser app from your activated environment, run `python app/server.py`.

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
