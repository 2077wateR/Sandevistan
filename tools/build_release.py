"""Build both downloadable installers from one compiled Studio and one wheel.

Prepare the Studio production build and the Windows Triton wheel as documented
in docs/windows.md. Run with Python 3.12, build, setuptools, wheel and Zig.
"""

import argparse
import gzip
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_windows_kit as windows


ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.7.0-preview.1"


def build_files(triton_wheel):
    # Reuse the audited allowlist and validate the wheel against its source.
    with TemporaryDirectory(prefix="sdv-build-") as tmp:
        windows.build(argparse.Namespace(
            output=Path(tmp), studio=ROOT / "studio", triton_wheel=triton_wheel,
            offline_wheels=None,
        ))
        with ZipFile(Path(tmp) / (windows.KIT + ".zip")) as kit:
            files = {
                name.removeprefix(windows.KIT + "/"): kit.read(name)
                for name in kit.namelist()
            }
    files["INSTALL.md"] = (ROOT / "INSTALL.md").read_bytes()
    files["VERSION"] = (VERSION + "\n").encode("ascii")
    files["tools/windows-cu128.txt"] = (ROOT / "tools/windows-cu128.txt").read_bytes()
    return files


def write_windows(filename, files):
    with ZipFile(filename, "w") as archive:
        for path, data in sorted(files.items()):
            info = ZipInfo("Sandevistan-Windows/" + path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def write_linux(filename, files):
    files = {path: data for path, data in files.items()
             if not path.endswith(".cmd") and path != "tools/windows-cu128.txt"}
    for name in ("install-linux.sh", "studio/start.sh"):
        files[name] = (ROOT / name).read_bytes()
    with filename.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for path, data in sorted(files.items()):
                info = tarfile.TarInfo("Sandevistan-Linux/" + path)
                info.mode = 0o755 if path.endswith(".sh") else 0o644
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triton-wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "releases" / VERSION)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = build_files(args.triton_wheel)
    win = out / f"Sandevistan-{VERSION}-Windows-x64.zip"
    linux = out / f"Sandevistan-{VERSION}-Linux-x86_64.tar.gz"
    write_windows(win, files)
    write_linux(linux, files)
    checksums = "".join(f"{windows.digest(p)}  {p.name}\n" for p in (linux, win))
    (out / "SHA256SUMS").write_text(checksums, encoding="ascii", newline="\n")
    print(checksums)


if __name__ == "__main__":
    main()
