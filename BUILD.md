# Build and release FaceMoE

GitHub builds need a GitHub account with repository write access. For local builds, [set up and activate Python](README.md#set-up-python) first. Sync the chosen runtime with uv or create a venv and install its pip requirements. Add the build dependencies as shown below.

## Push and start a GitHub build

1. Commit and push the changes, including `.github/workflows/build.yml` and `package.yml`. Use a feature branch and open a pull request if you want review before merging. `master` and `main` are branch names. The [repository's default branch](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-branches-in-your-repository/changing-the-default-branch) is the one that matters for registering the workflow.
2. If this is the first `build.yml` with `workflow_dispatch`, merge it to the default branch to enable manual runs. Once registered, a feature branch that contains both workflow files can be selected and built before merging its later changes. GitHub uses the selected branch's commit and takes `package.yml` from that same commit.
3. Go to **Actions → Build FaceMoE apps → Run workflow**. Select your branch. Leave CUDA unchecked for the three standard builds or enable it for the two additional CUDA archives. Click **Run workflow**. The workflow starts only by manual dispatch. A push, pull request, merge or tag creation by itself leaves it idle.
4. Open the run and check its branch, commit and job results. Download the requested archives from **Artifacts**. Artifacts require sign-in and repository read access and expire after seven days in this workflow. The web download may wrap the actual app archive in an outer ZIP.
5. Once you are ready to release, build and test the exact commit you intend to tag. Create a draft release under **Releases**, choose a tag for that commit, attach the tested archives and SHA-256 checksums, then publish. Release assets are the stable links for app users.

[Manual dispatch](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) · [Reusable workflows](https://docs.github.com/en/actions/how-tos/reuse-automations/reuse-workflows#calling-a-reusable-workflow) · [Download artifacts](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts) · [GitHub releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

From GitHub CLI, dispatch the default branch and then inspect the runs:

```bash
gh workflow run build.yml
gh run list --workflow build.yml
```

To build a feature branch with CUDA enabled, replace `my-feature` with its name:

```bash
gh workflow run build.yml --ref my-feature -f cuda=true
```

## Targets and Free-plan limits

| Archive | Native runner | Runtime |
| --- | --- | --- |
| `FaceMoE-windows-x64-cpu.zip` | `windows-2022` | CPU |
| `FaceMoE-linux-x64-cpu.tar.gz` | `ubuntu-22.04` | CPU |
| `FaceMoE-macos-arm64.zip` | `macos-15` | Apple silicon CPU and MPS when available |
| `FaceMoE-windows-x64-cu128.zip` | `windows-2022` | CUDA 12.8 and CPU |
| `FaceMoE-linux-x64-cu128.tar.gz` | `ubuntu-22.04` | CUDA 12.8 and CPU |

You can dispatch from any OS. Each job packages on its target platform. The standard runners listed here are available on GitHub Free. [Hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) · [PyInstaller platform support](https://pyinstaller.org/en/stable/)

- **Public repo.** Standard GitHub-hosted runner compute is free. Repository visibility also controls release access.
- **Private repo on Free.** GitHub currently lists **$12 of included compute per month** and **500 MB of artifact storage**. Standard Linux x64, Windows x64 and macOS jobs draw down compute at **$0.006**, **$0.010** and **$0.062** per minute respectively. Usage belongs to the repository owner's account. Check **Billing & licensing → Usage** before repeating the matrix. If a payment method is on file, use **Budgets and alerts** to cap paid overage.
- **Archives and capacity.** Start with the three standard jobs. Free allows up to 20 concurrent standard jobs, including up to five on macOS. Large CUDA wheels and archives can exhaust runner disk or artifact storage. With the Free plan, a native self-hosted runner is an option if you have the hardware. GitHub Release files must be **under 2 GiB each**. For a larger archive, link to a file host from the release. Download temporary artifacts promptly. Deleting them after download stops future storage accrual.

[Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions) · [Runner pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing) · [Actions limits](https://docs.github.com/en/actions/reference/limits) · [Release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas)

## Interpret a successful run

| What you can report | Evidence |
| --- | --- |
| **Build and CPU smoke test passed** | For each named target, dependencies installed, unit tests completed, PyInstaller built an app, the frozen app served its browser routes and ran a small CPU expert-routing forward, and GitHub uploaded the archive. The Mac job also extracted and checked the app bundle. Record the commit, run URL and any skipped tests. |
| **Released app works on a specific OS and device** | Download the exact release archive on a target machine, extract it, open it in the browser and run a real checkpoint. Confirm the selected CPU, CUDA or MPS backend. Record hardware, OS, archive hash and outcome. |
| **SCface experiment reproduced** | Run the full experiment from [Reproduce](REPRODUCIBILITY.md) and compare its logged metrics and configuration with the recorded run. |

The CUDA input builds CUDA-capable archives. The workflow's frozen checks use **CPU** on all targets. If CUDA was unchecked, the CUDA jobs will read **Skipped**. If a job fails, open its first red step to see whether the setup, tests, build, smoke check or upload failed.

## Build or test locally

For **uv**, sync with the build group, then activate `.venv` as shown in the [README](README.md#set-up-python). Use `--extra cu128` in place of `--extra cpu` for a CUDA build.

```bash
uv sync --locked --extra cpu --group build
```

For **pip**, finish the runtime setup and activate `.venv`, then install the build requirements.

```bash
python -m pip install -r requirements-build.txt
```

Either way, use the activated environment on the target OS.

```bash
python -m unittest discover -s tests -v
python -m PyInstaller --clean --noconfirm inference.spec
```

Package the entire `dist/FaceMoE/` directory on Linux or Windows or `dist/FaceMoE.app` on macOS. The app bundles its runtime. It reads checkpoints from the selected workspace, `~/FaceMoE` by default. On a target device, try **Results Explorer**, then download TinyFace from **Models & Setup** and run one comparison in **Custom Face Lab**.

For a full model forward from the packaged CLI on Linux:

```bash
./FaceMoE --self-test --device cuda:0 --smoke-checkpoint /absolute/path/to/model.pt
```

Use `.\FaceMoE.exe` on Windows or `./FaceMoE.app/Contents/MacOS/FaceMoE` on macOS. Use `--device cpu` for a CPU check and `--device mps` on a compatible Apple silicon Mac. Explicit device selection exposes accelerator failures. Use `--self-test --device cpu` alone to run the smaller check without a checkpoint.

## Mac compatibility and distribution

The current Mac download targets **Apple silicon**. `About This Mac` shows **Chip** on Apple silicon or **Processor** on Intel. A named download and clear release notes let users choose without asking each person. Some projects ship a Universal 2 app with both CPU architectures built in. Our pinned PyTorch 2.7.1 wheel for Python 3.12 supplies Apple silicon binaries. For Intel support, add a separate x86-64 CPU build and validate its real-checkpoint inference. Conda-forge lists Intel Mac packages for the same PyTorch and torchvision versions. This is a candidate runtime for a future Intel build. A universal package would need both architectures across the native dependencies. [Wheel files](https://pypi.org/project/torch/2.7.1/#files) · [Intel PyTorch](https://anaconda.org/conda-forge/pytorch/files/manage?channel=main&page=2&type=conda&version=2.7.1) · [Intel torchvision](https://anaconda.org/conda-forge/torchvision/files/manage?version=0.22.1) · [PyInstaller Mac architectures](https://pyinstaller.org/en/stable/feature-notes.html#macos-multi-arch-support)

The Mac CI job checks the archive on its runner. To claim a macOS version or MPS support for this app, test the exact download on that version and run the real-checkpoint command on the claimed backend. For a distributed Mac download, sign on a Mac runner with your team's Developer ID Application identity and notarize for Gatekeeper. Set `FACEMOE_CODESIGN_IDENTITY` before building. With an imported identity and a configured `notarytool` profile:

```bash
ditto -c -k --sequesterRsrc --keepParent dist/FaceMoE.app dist/FaceMoE-notary.zip
xcrun notarytool submit dist/FaceMoE-notary.zip --keychain-profile FACEMOE_NOTARY --wait
xcrun stapler staple dist/FaceMoE.app
spctl --assess --type execute dist/FaceMoE.app
ditto -c -k --sequesterRsrc --keepParent dist/FaceMoE.app dist/FaceMoE-macos-arm64.zip
```

[Apple notarization](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution) · [Stapling](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow/)
