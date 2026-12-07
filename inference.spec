import os
from pathlib import Path
import sys

from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH)
datas = [(str(root / source), destination) for source, destination in (
    ("LICENSE", "."), ("backbones/LICENSE", "backbones"),
    ("app/index.html", "app"), ("configs/experiment.json", "configs"),
)]
results = root / "results/all"
for path in sorted(results.rglob("*")):
    if path.is_file() and path.suffix in {".csv", ".html", ".json", ".md", ".svg", ".txt"}:
        datas.append((str(path), path.parent.relative_to(root).as_posix()))
for package in ("torch", "numpy", "pillow", "psutil"):
    datas += copy_metadata(package)

analysis = Analysis(
    [str(root / "app/server.py")], pathex=[str(root)], datas=datas,
    hiddenimports=["backbones.swin_moe"],
    excludes=["torchvision", "train", "tkinter", "pytest", "IPython", "matplotlib", "scipy", "pandas"],
)
pyz = PYZ(analysis.pure)
identity = os.environ.get("FACEMOE_CODESIGN_IDENTITY")
console = os.environ.get("FACEMOE_CONSOLE", "0" if sys.platform == "darwin" else "1") == "1"
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name="FaceMoE", upx=False,
          console=console, codesign_identity=identity)
folder = COLLECT(exe, analysis.binaries, analysis.datas, upx=False, name="FaceMoE")
if sys.platform == "darwin":
    app = BUNDLE(folder, name="FaceMoE.app", bundle_identifier="org.facemoe.scface",
                 codesign_identity=identity)
