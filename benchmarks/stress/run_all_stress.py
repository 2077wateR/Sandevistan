"""Seal one source manifest and run the three stress stages plus pytest."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from subprocess import PIPE, STDOUT, Popen
from time import monotonic
from xml.etree import ElementTree
import os
import sys

from benchmarks.stress.run_grid_endurance import write_json


ROOT = Path(__file__).resolve().parents[2]
PHASES = ("zoo", "grid", "fuzz", "tests")


def file_digest(name):
    with name.open("rb") as file:
        return sha256(file.read()).hexdigest()


def source_manifest():
    files = [Path("pyproject.toml")]
    for name in ("sandevistan", "tests", "benchmarks"):
        files.extend(path.relative_to(ROOT) for path in (ROOT / name).rglob("*.py"))
    return "".join(f"{file_digest(ROOT / path)}  {path.as_posix()}\n" for path in sorted(set(files)))


def execute(command, logfile):
    started = monotonic()
    with logfile.open("w", encoding="utf-8") as output:
        with Popen(command, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                   stdout=PIPE, stderr=STDOUT, text=True, bufsize=1) as child:
            for line in child.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
            status = child.wait()
    return {"exit_code": status, "elapsed_sec": monotonic() - started, "log": str(logfile)}


def _test_result(xml):
    if not xml.is_file():
        return None
    suite = next(ElementTree.parse(xml).iter("testsuite"))
    return {key: int(suite.attrib[key]) for key in ("tests", "failures", "errors", "skipped")}


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1700)
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--sample", type=int, default=64)
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if min(args.cases, args.gpus) < 1 or args.sample < 0:
        parser.error("Cases and GPUs must be positive and sample cannot be negative")
    out, data = args.out_dir.resolve(), args.data_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = source_manifest()
    digest = sha256(manifest.encode()).hexdigest()
    (out / "v1.7_stress_source.sha256").write_text(manifest, encoding="utf-8")
    print(f"Stress source manifest SHA-256 {digest}", flush=True)

    python = [sys.executable, "-u", "-m"]
    common = ["--data-dir", str(data), "--out-dir", str(out), "--gpus", str(args.gpus), "--source-sha256", digest]
    if args.smoke:
        common.append("--smoke")
    grid = [*python, "benchmarks.stress.run_grid_endurance", *common, "--sample", str(args.sample)]
    if args.strategies:
        grid += ["--strategies", *args.strategies]
    fuzz_report = out / "v1.7_stress_fuzz_report.txt"
    xml = out / "v1.7_stress_pytest.xml"
    commands = {
        "zoo": [*python, "benchmarks.stress.run_factor_zoo", *common, "--seed", str(args.seed)],
        "grid": grid,
        "fuzz": [*python, "benchmarks.stress.fuzz_ast", "--seed", str(args.seed), "--cases", str(args.cases),
                 "--report", str(fuzz_report), "--json", str(out / "v1.7_stress_fuzz_report.json"),
                 "--repro-dir", str(out / "fuzz_repros")],
        "tests": [*python, "pytest", "-q", "tests/", "-o", "junit_family=legacy", f"--junitxml={xml}"],
    }
    status = {"source_sha256": digest, "scale": "smoke" if args.smoke else "full", "stages": {}}
    path = out / "v1.7_stress_summary.json"
    for phase in args.phases:
        if source_manifest() != manifest:
            raise RuntimeError("Benchmarks and tests must share an unchanged source manifest")
        log = out / f"v1.7_stress_{phase}.log"
        result = execute(commands[phase], log)
        if source_manifest() != manifest:
            raise RuntimeError(f"Source changed during {phase}, so the resulting run cannot be sealed")
        status["stages"][phase] = result
        if phase == "fuzz" and fuzz_report.is_file():
            existing = fuzz_report.read_text(encoding="utf-8")
            fuzz_report.write_text(f"Source manifest SHA-256 {digest}\n\n" + existing, encoding="utf-8")
        if phase == "tests":
            result["counts"] = _test_result(xml)
            result["acceptance"] = bool(result["counts"] and not any(result["counts"][key] for key in
                                                                         ("failures", "errors", "skipped")))
            text = log.read_text(encoding="utf-8")
            (out / "v1.7_stress_test_report.txt").write_text(
                f"Source manifest SHA-256 {digest}\nPytest exit code {result['exit_code']}\n\n{text}", encoding="utf-8")
        write_json(path, status)
    return int(any(row["exit_code"] or row.get("acceptance") is False for row in status["stages"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
