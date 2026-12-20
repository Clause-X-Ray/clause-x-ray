# PyInstaller spec of the Windows desktop app (one-folder build). Run by
# scripts/build_desktop.py, which sets the environment variables read below; do not run
# PyInstaller on it by hand.
#
# Why one-folder and not one-file: a one-file exe unpacks itself to a temp folder on every
# start (slow, ~100+ MB written each time) and that unpack-and-run pattern is a classic
# antivirus false positive. The folder is zipped (portable) or installed (Inno Setup).
#
# What goes in: the app code, FastAPI/uvicorn, onnxruntime, tokenizers, pywebview, the int8
# ONNX model and the built frontend. What stays out: PyTorch, transformers and everything
# only training, export or data collection need (see EXCLUDES); the ONNX path never imports
# them, and leaving them out is what keeps the app small.
import json
import os
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parents[1]
MODEL_DIR = Path(os.environ["CLAUSE_XRAY_BUILD_MODEL"])
FRONTEND_DIR = Path(os.environ["CLAUSE_XRAY_BUILD_FRONTEND"])
BUILD_DIR = Path(os.environ["CLAUSE_XRAY_BUILD_DIR"])
APP_NAME = os.environ.get("CLAUSE_XRAY_BUILD_NAME", "Clause X-ray")

# Only the files the app reads: the int8 model, labels, tokenizer, and the export manifest
# (sizes and SHA-256, for support questions). Never the fp32 model.
MODEL_FILES = ["model.int8.onnx", "config.json", "tokenizer.json", "tokenizer_config.json", "export.json"]
datas = [(str(MODEL_DIR / f), "model") for f in MODEL_FILES if (MODEL_DIR / f).is_file()]
datas.append((str(FRONTEND_DIR), "frontend"))

EXCLUDES = [
    "torch", "torchvision", "transformers", "safetensors", "huggingface_hub", "accelerate",
    "onnx", "onnxscript", "onnx_ir", "sklearn", "scipy", "matplotlib", "IPython", "ipykernel",
    "jupyter_client", "nbconvert", "notebook", "tkinter", "pytest", "trafilatura", "google",
    "PIL", "sympy", "networkx", "jinja2",
    # Pulled in only through optional imports of other packages; the app never uses them.
    # lxml: only the collector's HTML functions (collect.extract) import it, lazily.
    "_pytest", "rich", "pygments", "markdown_it", "mdurl", "setuptools", "pkg_resources", "yaml",
    "fsspec", "tqdm", "threadpoolctl", "sqlite3", "lxml", "colorama",
]

a = Analysis(
    [str(Path(SPECPATH) / "desktop_entry.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    # uvicorn loads these by name from the config strings (http="h11", loop="asyncio",
    # lifespan="off"), which PyInstaller's import scan cannot see.
    hiddenimports=[
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.lifespan.off",
        "uvicorn.loops.asyncio",
    ],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)

# What is in the bundle, for the licence collection of the build script: top-level Python
# packages and the paths of native libraries.
manifest = {
    "modules": sorted({name.split(".")[0] for name, _, _ in a.pure}),
    "binaries": sorted(dest for dest, _, _ in a.binaries),
}
(BUILD_DIR / "bundle-contents.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    icon=str(BUILD_DIR / "app.ico"),
    version=str(BUILD_DIR / "version_info.txt"),
    # Windowed app: no console window. --self-test reports through the log and exit code.
    console=False,
    # UPX compression is off: compressed binaries are slower to start and a frequent
    # antivirus false positive.
    upx=False,
    debug=False,
    strip=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=APP_NAME)
