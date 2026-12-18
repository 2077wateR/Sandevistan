"""Assemble a Windows source kit, prebuilt Studio and installable wheel.

Run on x86-64 Linux or Windows with Python 3.12, build, setuptools, wheel
and ziglang==0.14.1. See docs/windows.md for the complete build commands.
"""

import argparse
import json
import os
import runpy
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
KIT = "Sandevistan-Windows-x64-preview"
TRITON_WHEEL_SHA256 = "189d8c57911aa9d2ff983a715e5c967b325f576307db60924cab22b501a36515"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def offline_bundle(kit, wheels, output):
    """Re-use the tested kit verbatim and add only the pinned runtime wheels."""
    lock = ROOT / "tools/windows-cu128.txt"
    expected = {
        line.split("--hash=sha256:")[1] for line in lock.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    }
    paths = sorted(wheels.glob("*.whl"))
    if not expected or len(paths) != len(expected) or {digest(p) for p in paths} != expected:
        raise ValueError("Use a dedicated wheel directory matching tools/windows-cu128.txt")
    name = "Sandevistan-Windows-x64-offline"
    with TemporaryDirectory(dir=output) as tmp:
        dest = Path(tmp) / (name + ".zip")
        with ZipFile(kit) as src, ZipFile(dest, "w") as archive:
            for item in src.namelist():
                if not item.startswith(KIT + "/"):
                    raise ValueError("Unexpected Windows kit layout")
                target = name + "/" + item.removeprefix(KIT + "/")
                archive.writestr(ZipInfo(target), src.read(item), compress_type=ZIP_DEFLATED, compresslevel=9)
            script = (ROOT / "tools/install-offline.cmd").read_text(encoding="ascii")
            archive.writestr(ZipInfo(name + "/install-offline.cmd"), script.replace("\n", "\r\n"))
            archive.writestr(ZipInfo(name + "/wheelhouse/windows-cu128.txt"), lock.read_bytes())
            for path in paths:
                # Already compressed. Stream the multi-GB PyTorch archive with ZIP64.
                entry = ZipInfo(name + "/wheelhouse/" + path.name)
                entry.file_size = path.stat().st_size
                with archive.open(entry, "w") as target, path.open("rb") as stream:
                    copyfileobj(stream, target, length=1 << 20)
        return dest.replace(output / dest.name)


def linux_worker(archive, staging, work):
    # Only the compiler inputs are read from the pinned Windows wheel.
    if digest(archive) != TRITON_WHEEL_SHA256:
        raise ValueError("Expected triton-windows 3.6.0.post26 for CPython 3.12 win_amd64")
    with ZipFile(archive) as wheel:
        for entry in ("triton/backends/nvidia/include/cuda.h", "triton/runtime/tcc/lib/cuda.def"):
            wheel.extract(entry, work)
    module = runpy.run_path(str(staging / "sandevistan/_remote_windows.py"))
    source = staging / "sandevistan/_cuda_worker.c"
    image = module["build_linux_worker"](source, work / "triton/backends/nvidia/include", work)
    if not image.startswith(b"\x7fELF\x02\x01") or b"libcuda.so.1" not in image or b"cuLaunchKernel" not in image:
        raise ValueError("Expected an x86-64 Linux CUDA driver worker")
    worker = source.with_name("_cuda_worker.linux-x86_64")
    worker.write_bytes(image)
    inputs = module["linux_source_digest"](source)
    worker.with_name(worker.name + ".sha256").write_text(f"{inputs}\n{digest(worker)}\n", encoding="ascii")


def studio_assets(studio, staging):
    dist = studio / "dist"
    destination = staging / "studio"
    destination.mkdir(exist_ok=True)
    for path in [*studio.glob("*.py"), studio / "README.md", studio / "requirements-ai.txt"]:
        copyfile(path, destination / path.name)
    for skill in ("rd-agent", "backtest", "workspace"):
        relative = Path("skills") / skill / "SKILL.md"
        (destination / relative).parent.mkdir(parents=True, exist_ok=True)
        copyfile(studio / relative, destination / relative)
    for pattern in ("plugins/__init__.py", "plugins/rdagent/*.py", "plugins/rdagent/requirements.lock"):
        for path in studio.glob(pattern):
            target = destination / path.relative_to(studio)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(path, target)
    (destination / "start.cmd").write_text((studio / "start.cmd").read_text(encoding="ascii"),
                                         encoding="ascii", newline="\r\n")
    if not (dist / "index.html").is_file() or not list((dist / "assets").glob("index-*.js")):
        raise FileNotFoundError("Build the Studio bundle first")
    for pattern in ("index.html", "mark.svg", "theme.js", "assets/*.js", "assets/*.css", "assets/*.woff2"):
        for asset in dist.glob(pattern):
            target = staging / "studio/dist" / asset.relative_to(dist)
            target.parent.mkdir(exist_ok=True, parents=True)
            copyfile(asset, target)
    # Local components and fonts ship in the bundle outside of npm's dependency tree.
    notices = []
    for path in (
        "src/prism/shared/arc/free/LICENSE.txt",
        "src/prism/shared/arc/fonts/geist-OFL.txt",
        "src/prism/shared/arc/fonts/inter-OFL.txt",
        "src/prism/shared/dashboardcn/LICENSE.txt",
    ):
        notices.extend((path, (studio / path).read_text(encoding="utf-8")))
    modules = json.loads((studio / "package-lock.json").read_bytes())["packages"]
    for name, package in sorted(modules.items()):
        if not name or package.get("dev"):
            continue
        folder = studio / name
        files = [p for p in folder.iterdir() if p.name.lower().startswith(("license", "licence", "copying"))]
        if not files:
            raise FileNotFoundError(f"Missing license for {name}")
        notices.append(f"{name.removeprefix('node_modules/')} {package['version']}")
        notices.extend(p.read_text(encoding="utf-8") for p in sorted(files))
    (staging / "studio/THIRD-PARTY.txt").write_text("\n\n".join(notices), encoding="utf-8")


def build(args):
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="sdv-kit-") as tmp:
        base = Path(tmp)
        stage = base / KIT
        # Explicit source list avoids copying user data, keys, models, caches,
        # local virtual environments and unrelated working-tree files.
        for pattern in (
            "pyproject.toml", "LICENSE", "README.md", "README_ZH.md", "install-windows.cmd",
            "assets/*.svg", "assets/studio/*.png", "docs/assets/*.svg", "docs/windows.md", "docs/api.md",
            "docs/architecture.md", "docs/benchmarks.md", "docs/remote-grid.md", "docs/compatibility.md",
            "sandevistan/*.py", "sandevistan/_shared_rank.cu", "sandevistan/_cuda_worker.c", "sandevistan/_cuda_cache.h",
            "sandevistan/_cuda_cache_windows.h", "sandevistan/_cuda_market.h", "sandevistan/_cuda_pipeline.h",
            "tools/validate_studio.py", "tools/validate_nodes.py",
        ):
            for path in ROOT.glob(pattern):
                target = stage / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                if path.suffix == ".cmd":
                    target.write_text(path.read_text(encoding="ascii"), encoding="ascii", newline="\r\n")
                else:
                    copyfile(path, target)
        if not (stage / "docs/windows.md").is_file():
            raise FileNotFoundError("Missing docs/windows.md")
        studio_assets(args.studio, stage)
        linux_worker(args.triton_wheel, stage, base)
        files = [p for p in stage.rglob("*") if p.is_file()]
        env = dict(os.environ, SOURCE_DATE_EPOCH=os.environ.get("SOURCE_DATE_EPOCH", "315532800"))
        subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--wheel", "--outdir", "wheels"],
                       cwd=stage, env=env, check=True)
        wheel, = (stage / "wheels").glob("*.whl")
        files.append(wheel)
        with ZipFile(wheel) as package:
            for item in files:
                if (item.parent == stage / "sandevistan"
                        and package.read(item.relative_to(stage).as_posix()) != item.read_bytes()):
                    raise ValueError(f"Wheel differs from source: {item.name}")
        kit = base / (KIT + ".zip")
        with ZipFile(kit, "w") as archive:
            for path in sorted(files):
                info = ZipInfo(path.relative_to(base).as_posix())
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        for item in (wheel, kit):
            copyfile(item, out / item.name)
        artifacts = [kit, wheel]
        if args.offline_wheels:
            artifacts.append(offline_bundle(kit, args.offline_wheels, out))
        checksums = "".join(f"{digest(item)}  {item.name}\n" for item in artifacts)
        (out / "SHA256SUMS").write_text(checksums, encoding="ascii")
        print(checksums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triton-wheel", type=Path, required=True)
    parser.add_argument("--studio", type=Path, default=ROOT / "studio")
    parser.add_argument("--offline-wheels", type=Path, help="Dedicated folder downloaded from tools/windows-cu128.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/windows-native")
    build(parser.parse_args())
