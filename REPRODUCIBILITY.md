# Reproduce the SCface experiment

## Environment

Follow [Set up Python](README.md#set-up-python). Sync the CUDA 12.8 environment with uv, or create and activate a Python 3.12 venv and install `requirements-cu128.txt` with pip. All commands below use `python` from the activated environment. For report-only use, the CPU runtime is sufficient.

## Reference run and hardware

`results/all/` records the experiment from source revision [`ea977be3`](https://github.com/Riyadh-kh/COSC635-Project/tree/ea977be3dbf8f11e28a1c121057c5fb535b64890). Its experiment manifest identifies the source, prepared inputs, effective settings and each selected checkpoint by hash. Reruns with the combined source belong in a new results directory.

| Item | Reference run | Rerun dependency |
| --- | --- | --- |
| Host | Linux x86-64, kernel 6.18.60-1-lts, glibc 2.44 | Linux or Windows x64 with a supported NVIDIA driver for the documented CUDA path |
| CPU and RAM | Core i9-11900K, 16 logical CPUs, 62.69 GiB RAM | Enough host RAM to load the model and checkpoint state. Match the host and thread counts for timing comparisons. |
| Accelerator | RTX 3080 Ti, 11.68 GiB VRAM, driver 615.78.08 | CUDA-capable NVIDIA GPU and driver compatible with the CUDA 12.8 wheel. The runner measures free VRAM and tests the configured training step. |
| Runtime | Python 3.12.13, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, NumPy 1.26.4, Pillow 10.4.0 | Python 3.12 and the CUDA extra in `uv.lock` |
| Threads | 8 Torch threads and 8 interop threads | Record the effective runtime for timing comparisons. |
| Disk | About 1.86 GB per full model file | Allow space for raw/aligned data, pretrained weights plus each seed's `best.pt` and larger `last.pt`, and one temporary checkpoint. |

Measured peak **allocated** VRAM during the reference training runs was about 1.96 GiB for classifier warm-up, 6.65 GiB for partial and 7.68 GiB for full. See the [memory preflight](results/all/memory_preflight.json) for reserved memory and free capacity. Use the preflight on the target machine before comparing performance.

## Inputs and preparation

```bash
python preprocess.py --download data
python preprocess.py --download tinyface
python preprocess.py --raw data/SCface_database --output data/prepared
```

If Kaggle requests authentication, obtain [SCface version 1](https://www.kaggle.com/datasets/yazkarajih/scface) through an authorized account and extract its `SCface_database` directory into `data/`. Follow the [SCface release terms](https://www.scface.org/SCface_release_agreement.pdf). The model downloads use the [official FaceMoE weights](https://huggingface.co/kartiknarayan/FaceMoE/tree/17296be68de1cba76da667cb3a158494c780edb8) and verify SHA-256. TinyFace loads directly. To create the upstream wrapped checkpoint format, run:

```bash
python preprocess.py --convert-checkpoint weights/tinyface/model.pt --output weights/tinyface/checkpoint_gpu_0.pt
```

Preparation selects 2,080 visible images and writes the aligned PNGs, `manifest.csv`, `preparation.json` and World/Development previews. Check `data/prepared/preview/` for alignment before training.

| Partition | Subjects | Prepared images | Use |
| --- | --- | ---: | --- |
| World | 001–043 | 688 | ImageFolder training |
| Development | 044–087 | 704 | 44 gallery + 660 probes for checkpoint selection |
| Test | 088–130 | 688 | 43 gallery + 645 probes for final evaluation |

## Run the experiment

```bash
python train.py --stage all --device cuda:0
python evaluate.py --final --device cuda:0
```

Stage 0 is evaluated on Development before adaptation. Stage 1 trains the CosFace head and Stage 2 selects each seed's partial checkpoint by Development Rank-1. Run the final command after fixing settings. To recover from an interruption, repeat the same training command with `--resume`; it restores at an epoch boundary. Reports use batch-1 FP32 device-resident latency across declared probes. See [Design choices](DESIGN_CHOICES.md) for the timing scope.

To reproduce the included suite with the optional full and BRIAR comparisons, run the following **instead of** the two commands above. The archived Test set has already been evaluated. A new exploratory analysis of it is not independent validation.

```bash
python preprocess.py --download briar
python train.py --stage all --device cuda:0 --include-full --briar-checkpoint weights/briar/model.pt --results results/reproduction --weights weights/reproduction --final-test
```

| Evidence | Where it is saved |
| --- | --- |
| Settings, source and data hashes, selected models | `configuration.json`, `experiment.json` and `runs/*/seed_*/config.json` |
| Dev and Test metrics, probe errors, routing and plots | `report_dev.md`, `report.md`, `dev/`, `test/` and `plots/` |
| Training and performance measurements | `runs/`, `benchmarks/`, `memory_preflight.json` and `curves.html` |
| Trained checkpoints | `weights/<run>/partial/seed_*/best.pt`, plus `full/` when requested |

The [archived manifest](results/all/experiment.json) lists the original filenames and SHA-256 values. The [seed-2 release asset](https://github.com/Riyadh-kh/COSC635-Project/releases/latest/download/partial_seed_2_best.pt) is the documented demo checkpoint. Live availability requires access to that release. Other selected checkpoint files must be obtained from the experiment owner or regenerated by training. For the submission, publish authorized checkpoints separately and list each file's SHA-256 alongside the report.

Re-render the recorded results without new inference:

```bash
python evaluate.py --report --results results/all
```

The included failure indexes give representative probe IDs and both cosine scores. With authorized data and the matching checkpoints, a fresh evaluation generates the local face panels and embeddings. Keep those outputs with the controlled data.
