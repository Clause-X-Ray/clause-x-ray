"""Build the Windows desktop app: app folder, portable zip, optional installer, checksums.

Where this fits: step 4 of docs/app-plan.md; the release checklist is in docs/app.md. Run
it on Windows x64 after `clause-xray export-onnx` (the model) and with the frontend
dependencies available (it runs `npm ci` and `npm run build` itself unless
--skip-frontend):

    uv run --no-default-groups --group app --group desktop --group build python scripts/build_desktop.py

Stages (``--stage``, default ``all``), separate so CI can sign the exe in between
(.github/workflows/release-windows.yml):

1. ``app``: frontend build, icon and version resource, PyInstaller one-folder build
   (packaging/windows/clause_x_ray.spec), licence files, then the packaged exe's
   ``--self-test`` (classifies a sample offline with the network guard on; the build fails
   if that fails). Output: ``build/desktop/clause-x-ray-<version>-windows-x64/``.
2. ``package``: the portable zip ``dist/clause-x-ray-<version>-windows-x64.zip`` and, if
   Inno Setup 6 is installed, the installer ``...-setup.exe``; otherwise skipped with a
   message.
3. ``checksums``: ``dist/SHA256SUMS.txt`` over the final files.

Every step is logged through ``clause_xray.log`` (console + ``logs/``). The build is as
reproducible as PyInstaller allows: dependencies come from uv.lock, PYTHONHASHSEED is fixed,
and the zip has a fixed file order and timestamps. The executables themselves still carry
build timestamps, so two builds are not byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clause_xray import __version__
from clause_xray.log import setup_logging, step

log = logging.getLogger("clause_xray.build")

APP_NAME = "Clause X-ray"
PACKAGING = ROOT / "packaging" / "windows"
BUILD = ROOT / "build" / "desktop"
DIST = ROOT / "dist"
DEFAULT_MODEL = ROOT / "models" / "gbert-base-seed43-onnx"
FRONTEND = ROOT / "frontend"
RELEASE = f"clause-x-ray-{__version__}-windows-x64"
APP_DIR = BUILD / RELEASE
REQUIRED_MODEL_FILES = ("model.int8.onnx", "config.json", "tokenizer.json")
INNO_CANDIDATES = (
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Inno Setup 6" / "ISCC.exe",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Inno Setup 6" / "ISCC.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
)
# Fixed timestamp inside the zip (the zip format starts at 1980): same files, same zip.
ZIP_DATE = (2026, 1, 1, 0, 0, 0)

# Model and data licence. AGB-DE is CC-BY-SA 4.0, so the fine-tuned model is shared alike.
MODEL_LICENSE = """\
Clause X-ray: model and data licence
=====================================

The classification model in the folder "model" is gbert-base (deepset), fine-tuned on the
AGB-DE dataset, and exported to ONNX with int8 quantization.

AGB-DE: Daniel Braun and Florian Matthes, "AGB-DE: A Corpus for the Automated Legal
Assessment of Clauses in German Consumer Contracts", ACL 2024.
https://github.com/DaBr01/AGB-DE, licensed under CC BY-SA 4.0.

Because the model is trained on AGB-DE, the model files are licensed under the
Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0):
https://creativecommons.org/licenses/by-sa/4.0/

The program code of Clause X-ray is licensed separately (see LICENSE). The licences of the
bundled third-party components are listed in THIRD-PARTY-NOTICES.txt.
"""


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    log.debug("$ %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def human_mb(n: int) -> float:
    return round(n / 1e6, 1)


def folder_size(path: Path) -> tuple[int, int]:
    files = [p for p in path.rglob("*") if p.is_file()]
    return sum(p.stat().st_size for p in files), len(files)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------
# Stage 1: the app folder
# ---------------------------------------------------------------------------------------


def check_model(model_dir: Path) -> None:
    missing = [f for f in REQUIRED_MODEL_FILES if not (model_dir / f).is_file()]
    if missing:
        raise SystemExit(
            f"{model_dir} lacks {', '.join(missing)}. Export the model first: "
            "uv run --group app --group encoder --group export --group desktop clause-xray export-onnx"
        )
    info = json.loads((model_dir / "export.json").read_text(encoding="utf-8")) if (model_dir / "export.json").is_file() else {}
    log.info("Model: %s (source %s, %.1f MB int8)", model_dir, info.get("source_model", "?"),
             (model_dir / "model.int8.onnx").stat().st_size / 1e6)


def build_frontend(skip: bool) -> Path:
    dist = FRONTEND / "dist"
    if not skip:
        npm = shutil.which("npm") or shutil.which("npm.cmd")
        if npm is None:
            raise SystemExit("npm not found: install Node.js, or pass --skip-frontend with a built frontend/dist")
        with step("Frontend: npm ci"):
            run([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND)
        with step("Frontend: npm run build (type-check + Vite)"):
            run([npm, "run", "build"], cwd=FRONTEND)
    if not (dist / "index.html").is_file():
        raise SystemExit(f"No built frontend in {dist}")
    return dist


def make_icon(out: Path) -> None:
    """The logo mark (frontend/public/favicon.svg) drawn with Pillow as a multi-size .ico.

    Drawn from the same coordinates instead of rasterising the SVG: no SVG renderer (cairo)
    is needed on the build machine. A light tile behind the dark strokes keeps the icon
    readable on dark taskbars.
    """
    from PIL import Image, ImageDraw

    size, s = 256, 256 / 24
    ink, accent = (14, 26, 36, 255), (29, 88, 114, 255)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, size - 1, size - 1), radius=40, fill=(244, 247, 250, 255))

    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * s, y * s)

    def line(points, color, width):
        d.line([pt(*p) for p in points], fill=color, width=round(width * s))

    line([(5, 2.5), (15.5, 2.5), (19.5, 6.5), (19.5, 21.5), (5, 21.5), (5, 2.5)], ink, 1.6)
    line([(15.5, 2.5), (15.5, 6.5), (19.5, 6.5)], ink, 1.6)
    for y, x2 in ((8, 13.5), (10.75, 16.5), (16.5, 16), (19.25, 12)):
        line([(8, y), (x2, y)], ink, 1.5)
    line([(8, 13.75), (14.5, 13.75)], accent, 2.1)
    line([(2.5, 13.75), (21.5, 13.75)], accent, 1.05)
    img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def write_version_info(out: Path) -> None:
    """Windows version resource: product name and version in the exe's file properties.

    Also a requirement of signing services (SignPath checks product name and version).
    """
    nums = [int(x) for x in __version__.split(".")[:3]] + [0]
    t = tuple(nums[:4])
    out.write_text(
        f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={t}, prodvers={t}, mask=0x3f, flags=0x0, OS=0x40004,
                    fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040704B0', [
      StringStruct('CompanyName', 'Clause X-ray contributors'),
      StringStruct('FileDescription', '{APP_NAME}'),
      StringStruct('FileVersion', '{__version__}'),
      StringStruct('InternalName', '{APP_NAME}'),
      StringStruct('LegalCopyright', 'Code: Apache-2.0. Model: CC BY-SA 4.0.'),
      StringStruct('OriginalFilename', '{APP_NAME}.exe'),
      StringStruct('ProductName', '{APP_NAME}'),
      StringStruct('ProductVersion', '{__version__}')])]),
    VarFileInfo([VarStruct('Translation', [0x0407, 1200])])
  ]
)
""",
        encoding="utf-8",
    )


def pyinstaller(model_dir: Path, frontend_dist: Path) -> Path:
    env = dict(os.environ)
    env.update(
        CLAUSE_XRAY_BUILD_MODEL=str(model_dir),
        CLAUSE_XRAY_BUILD_FRONTEND=str(frontend_dist),
        CLAUSE_XRAY_BUILD_DIR=str(BUILD),
        CLAUSE_XRAY_BUILD_NAME=APP_NAME,
        # Fixed hash seed: PyInstaller's docs recommend it for reproducible builds.
        PYTHONHASHSEED="0",
    )
    run(
        [sys.executable, "-m", "PyInstaller", str(PACKAGING / "clause_x_ray.spec"), "--noconfirm", "--clean",
         "--log-level", "WARN", "--distpath", str(BUILD / "pyinstaller-dist"), "--workpath", str(BUILD / "work")],
        env=env,
    )
    out = BUILD / "pyinstaller-dist" / APP_NAME
    if APP_DIR.exists():
        shutil.rmtree(APP_DIR)
    shutil.move(str(out), str(APP_DIR))
    return APP_DIR


def _dist_license_files(dist: md.Distribution) -> list[tuple[str, str]]:
    """(file name, text) of a distribution's licence files from its metadata."""
    found = []
    for f in dist.files or []:
        name = Path(str(f)).name.upper()
        if any(k in name for k in ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")) and ".dist-info" in str(f):
            try:
                found.append((Path(str(f)).name, Path(f.locate()).read_text(encoding="utf-8", errors="replace")))
            except (FileNotFoundError, OSError):
                continue
    return found


def collect_licenses(app_dir: Path) -> pd.DataFrame:
    """LICENSE, model licence and the licences of every bundled component into app_dir/licenses.

    Python packages: the top-level modules and native libraries PyInstaller put in the bundle
    (written by the spec to bundle-contents.json), mapped to their distributions. JavaScript:
    the production dependencies of the frontend (``npm ls --omit=dev``), whose code is in the
    built bundle. Plus the Python runtime itself. Returns the table written to
    THIRD-PARTY-NOTICES.txt.
    """
    out = app_dir / "licenses"
    if out.exists():
        shutil.rmtree(out)
    (out / "third-party").mkdir(parents=True)
    if (ROOT / "LICENSE").is_file():
        shutil.copy2(ROOT / "LICENSE", app_dir / "LICENSE.txt")
    else:
        log.warning("No LICENSE file in the repo yet (planned: Apache-2.0). Add it before a release.")
    (app_dir / "MODEL-AND-DATA-LICENSE.txt").write_text(MODEL_LICENSE, encoding="utf-8")

    contents = json.loads((BUILD / "bundle-contents.json").read_text(encoding="utf-8"))
    top = set(contents["modules"]) | {Path(b).parts[0].split(".")[0] for b in contents["binaries"] if len(Path(b).parts) > 1}
    by_module = md.packages_distributions()
    names = sorted({d for m in top for d in by_module.get(m, [])} - {"clause-xray"}, key=str.lower)
    rows = []
    for name in names:
        dist = md.distribution(name)
        meta = dist.metadata
        lic = meta.get("License-Expression") or meta.get("License") or ""
        if not lic or len(lic) > 80:
            classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
            lic = "; ".join(classifiers) or (lic[:80] + "…" if lic else "see licence file")
        files = _dist_license_files(dist)
        for fname, text in files:
            (out / "third-party" / f"{dist.name}-{fname}").write_text(text, encoding="utf-8")
        rows.append({"Component": dist.name, "Version": dist.version, "Kind": "Python", "Licence": lic,
                     "Licence files": len(files)})

    py_license = Path(sys.base_prefix) / "LICENSE.txt"
    if py_license.is_file():
        shutil.copy2(py_license, out / "third-party" / "Python-LICENSE.txt")
    rows.append({"Component": "Python", "Version": sys.version.split()[0], "Kind": "Runtime",
                 "Licence": "PSF-2.0", "Licence files": int(py_license.is_file())})

    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if npm and (FRONTEND / "node_modules").is_dir():
        res = subprocess.run([npm, "ls", "--omit=dev", "--all", "--parseable"], cwd=FRONTEND,
                             capture_output=True, text=True, check=False)
        for line in sorted(set(res.stdout.splitlines())):
            pkg_dir = Path(line)
            pkg_json = pkg_dir / "package.json"
            if pkg_dir == FRONTEND or not pkg_json.is_file():
                continue
            pkg = json.loads(pkg_json.read_text(encoding="utf-8"))
            lic_files = [p for p in pkg_dir.iterdir() if p.is_file() and p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING"))]
            for p in lic_files:
                safe = pkg["name"].replace("/", "__")
                shutil.copy2(p, out / "third-party" / f"npm-{safe}-{p.name}")
            rows.append({"Component": pkg["name"], "Version": pkg.get("version", ""), "Kind": "JavaScript",
                         "Licence": str(pkg.get("license", "see licence file")), "Licence files": len(lic_files)})
    else:
        log.warning("frontend/node_modules missing: JavaScript licences not collected")

    table = pd.DataFrame(rows).sort_values(["Kind", "Component"], key=lambda s: s.str.lower()).reset_index(drop=True)
    header = (
        f"Third-party components bundled with {APP_NAME} {__version__}\n"
        "Licence texts: licenses/third-party/. Generated by scripts/build_desktop.py.\n\n"
    )
    (app_dir / "THIRD-PARTY-NOTICES.txt").write_text(header + table.to_string(index=False) + "\n", encoding="utf-8")
    missing = table[table["Licence files"] == 0]
    if len(missing):
        log.warning("No licence file found for %d components (check by hand): %s",
                    len(missing), ", ".join(missing["Component"]))
    return table


def write_privacy_and_settings(app_dir: Path) -> None:
    """PRIVACY.txt and settings.ini next to the exe.

    settings.ini says ``check=false``: that is the zip's default, because nobody was asked
    (SignPath Foundation: contacting a host the user did not choose needs the user's say).
    The installer shows PRIVACY.txt and overwrites settings.ini from its own option.
    """
    shutil.copy2(PACKAGING / "PRIVACY.txt", app_dir / "PRIVACY.txt")
    (app_dir / "settings.ini").write_text(  # ASCII: Windows' INI API keeps editing it as such
        "; Clause X-ray settings. See PRIVACY.txt.\n"
        "[updates]\n"
        "; true: ask GitHub once per start whether a newer version exists (no documents are sent).\n"
        "check=false\n",
        encoding="utf-8",
    )


def self_test(app_dir: Path) -> float:
    """Run the packaged exe with --self-test; return the wall time. Fails the build on error.

    LOCALAPPDATA points to the build folder, so the test writes no logs into the builder's
    own app data, and the log can be read back here.
    """
    appdata = BUILD / "selftest-appdata"
    shutil.rmtree(appdata, ignore_errors=True)
    env = dict(os.environ, LOCALAPPDATA=str(appdata))
    start = time.perf_counter()
    rc = subprocess.run([str(app_dir / f"{APP_NAME}.exe"), "--self-test"], env=env, timeout=300, check=False).returncode
    took = time.perf_counter() - start
    logs = sorted((appdata / APP_NAME / "logs").glob("*-desktop.log"))
    lines = logs[-1].read_text(encoding="utf-8").splitlines() if logs else []
    for line in lines:
        if "Self-test" in line or "ERROR" in line or "Blocked" in line:
            log.info("  exe: %s", line.split(": ", 1)[-1])
    if rc != 0:
        raise SystemExit(f"The packaged app's self-test failed (exit code {rc}); log: {logs[-1] if logs else 'none'}")
    return took


def stage_app(model_dir: Path, skip_frontend: bool) -> None:
    if sys.platform != "win32":
        raise SystemExit("The Windows build runs on Windows only")
    check_model(model_dir)
    frontend_dist = build_frontend(skip_frontend)
    BUILD.mkdir(parents=True, exist_ok=True)
    with step("Icon and version resource"):
        make_icon(BUILD / "app.ico")
        write_version_info(BUILD / "version_info.txt")
    with step("PyInstaller one-folder build"):
        app_dir = pyinstaller(model_dir, frontend_dist)
    with step("Licence files"):
        table = collect_licenses(app_dir)
        log.info("%d bundled components listed in THIRD-PARTY-NOTICES.txt", len(table))
    with step("Privacy text and settings.ini (update check off)"):
        write_privacy_and_settings(app_dir)
    with step("Self-test of the packaged app (offline, network guard on)"):
        took = self_test(app_dir)
        log.info("Self-test process (start, load model, classify, stop): %.1fs", took)
    size, n = folder_size(app_dir)
    model_size = (app_dir / "_internal" / "model" / "model.int8.onnx").stat().st_size
    summary = pd.DataFrame(
        {"Value": [str(app_dir), f"{human_mb(size)} MB", n, f"{human_mb(model_size)} MB",
                   f"{human_mb(size - model_size)} MB", f"{took:.1f} s"]},
        index=pd.Index(["App folder", "Size on disk", "Files", "Model (int8)", "App without model",
                        "Self-test wall time"], name=f"{APP_NAME} {__version__}"),
    )
    log.info("App folder:\n%s", summary.to_string())


# ---------------------------------------------------------------------------------------
# Stage 2 and 3: zip, installer, checksums
# ---------------------------------------------------------------------------------------


def make_zip(app_dir: Path, out: Path) -> None:
    """Portable zip with a top-level folder, sorted entries and fixed timestamps."""
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(app_dir.rglob("*")):
            if p.is_file():
                info = zipfile.ZipInfo(f"{RELEASE}/{p.relative_to(app_dir).as_posix()}", ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                with open(p, "rb") as f:
                    z.writestr(info, f.read(), compresslevel=9)


def find_iscc() -> Path | None:
    found = shutil.which("ISCC") or shutil.which("ISCC.exe")
    if found:
        return Path(found)
    return next((p for p in INNO_CANDIDATES if p.is_file()), None)


def stage_package(no_installer: bool) -> None:
    if not (APP_DIR / f"{APP_NAME}.exe").is_file():
        raise SystemExit(f"No app folder at {APP_DIR}: run --stage app first")
    DIST.mkdir(exist_ok=True)
    zip_path = DIST / f"{RELEASE}.zip"
    with step(f"Zip {zip_path.name}"):
        make_zip(APP_DIR, zip_path)
    log.info("%s: %.1f MB", zip_path.name, zip_path.stat().st_size / 1e6)
    if no_installer:
        log.info("Installer skipped (--no-installer)")
        return
    iscc = find_iscc()
    if iscc is None:
        log.info("Inno Setup 6 not found: installer skipped. The zip is the release file; "
                 "install Inno Setup 6 (https://jrsoftware.org/isinfo.php) to build the installer too.")
        return
    with step(f"Installer with {iscc}"):
        run([str(iscc), "/Q", f"/DAppVersion={__version__}", f"/DSourceDir={APP_DIR}", f"/DOutputDir={DIST}",
             f"/DIconFile={BUILD / 'app.ico'}", str(PACKAGING / "clause-x-ray.iss")])


def stage_checksums() -> None:
    files = sorted(p for p in DIST.glob(f"{RELEASE}*") if p.suffix in (".zip", ".exe"))
    if not files:
        raise SystemExit(f"Nothing to checksum in {DIST}")
    lines = [f"{sha256(p)}  {p.name}" for p in files]
    # LF on purpose: write_text would write CRLF on Windows, and `sha256sum -c` on Linux (the
    # release job, and users checking the download) reads the CR as part of the file name.
    (DIST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    table = pd.DataFrame(
        {"Size (MB)": [human_mb(p.stat().st_size) for p in files], "SHA-256": [line.split()[0] for line in lines]},
        index=pd.Index([p.name for p in files], name="Release file"),
    )
    log.info("Wrote %s:\n%s", DIST / "SHA256SUMS.txt", table.to_string())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=["all", "app", "package", "checksums"], default="all")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL, help="folder from `clause-xray export-onnx`")
    p.add_argument("--skip-frontend", action="store_true", help="use the existing frontend/dist")
    p.add_argument("--no-installer", action="store_true", help="do not build the Inno Setup installer")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    setup_logging(1 if args.verbose else 0, command="build-desktop")
    log.info("Building %s %s (%s)", APP_NAME, __version__, args.stage)
    t0 = time.perf_counter()
    if args.stage in ("all", "app"):
        stage_app(args.model_dir.resolve(), args.skip_frontend)
    if args.stage in ("all", "package"):
        stage_package(args.no_installer)
    if args.stage in ("all", "checksums"):
        stage_checksums()
    log.info("Build done in %.0fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
