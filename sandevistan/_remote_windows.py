"""Native Windows controller I/O and tooling for Windows x64 CUDA workers."""

import os
import re
import subprocess
import sys
from functools import wraps
from hashlib import sha256
from pathlib import Path
from shutil import copyfile, copytree
from threading import Condition, Thread
from time import monotonic


class WindowsPipes:
    """Binary OpenSSH stdio with an idle deadline for blocking Windows pipes.

    Windows select() supports sockets only. A single watchdog per connection
    interrupts a blocked read *or* write by terminating our local SSH client.
    Only active I/O is timed, never time spent compiling or evaluating a grid.
    """

    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self._condition = Condition()
        self._deadlines = {}
        self._stopped = self._expired = False
        self._watchdog = Thread(target=self._watch, name="sdv-ssh-timeout", daemon=True)

    def __enter__(self):
        self._watchdog.start()
        return self

    def __exit__(self, *_):
        with self._condition:
            self._stopped = True
            self._condition.notify()
        self._watchdog.join()

    def _watch(self):
        with self._condition:
            while not self._stopped:
                if not self._deadlines:
                    self._condition.wait()
                    continue
                remaining = min(self._deadlines.values()) - monotonic()
                if remaining <= 0:
                    self._expired = True
                    self.process.kill()
                    return
                self._condition.wait(remaining)

    def transfer(self, view, write):
        operation = self.process.stdin.write if write else self.process.stdout.readinto
        try:
            with self._condition:
                # The reader may still be waiting for A while we write B.
                self._deadlines[write] = monotonic() + self.timeout
                self._condition.notify()
            while view:
                # Bound the time between progress checks and avoid the CRT's
                # signed 32-bit I/O size limit for large memory views.
                count = operation(view[:65536])
                if not count:
                    raise EOFError("CUDA worker disconnected during a transfer")
                view = view[count:]
                if view:
                    with self._condition:
                        self._deadlines[write] = monotonic() + self.timeout
        except OSError as exc:
            raise EOFError(f"CUDA worker pipe failed: {exc}") from exc
        finally:
            with self._condition:
                self._deadlines.pop(write, None)
                self._condition.notify()
                if self._expired:
                    raise TimeoutError(f"CUDA worker idle for {self.timeout}s")


def _tcc_root(tcc, directory):
    if str(tcc).isascii():
        return []
    # TinyCC uses an ANSI path to find tccdefs.h and its .def files.
    # Relative paths work even on volumes without 8.3 short names.
    for folder in ("include", "lib"):
        copytree(tcc.parent / folder, directory / folder)
    return ["-B."]


def native_worker(source, include, directory):
    """Use the compiler and CUDA import definitions shipped by triton-windows."""
    tcc = include.parents[2] / "runtime/tcc/tcc.exe"
    # Keep command-line arguments short and ASCII, even when the repository
    # or the user's profile contains spaces or non-ASCII characters.
    (directory / "worker.c").write_bytes(source.read_bytes())
    for name in ("_cuda_cache.h", "_cuda_cache_windows.h", "_cuda_market.h", "_cuda_pipeline.h"):
        copyfile(source.with_name(name), directory / name)
    (directory / "cuda.h").write_bytes((include / "cuda.h").read_bytes())
    try:
        flags = _tcc_root(tcc, directory)
        subprocess.run([str(tcc), *flags, "-I.", "worker.c", "-lcuda", "-o", "worker.exe"],
                       cwd=directory, check=True, capture_output=True, text=True, errors="replace")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Cannot build the Windows CUDA worker. Check triton-windows and its bundled TinyCC. "
            + (getattr(exc, "stderr", "") or str(exc))
        ) from exc
    return (directory / "worker.exe").read_bytes()


def _windows_launcher(source):
    """Correct the Win32 symbol check before Triton computes its cache key."""
    old = "long error = GetLastError();"
    lookup = "cuLaunchKernelExHandle = getLaunchKernelExHandle();"
    if ('GetProcAddress((HMODULE)handle, "cuLaunchKernelEx")' not in source
            or source.count(old) != 1 or source.count(lookup) != 1):
        return source
    # GetProcAddress can succeed without clearing the thread's last error.
    # This lookup happens under Py_BEGIN_ALLOW_THREADS, but its failure path
    # uses the Python C API. Reacquire the GIL for this one-time lookup.
    return source.replace(old, "long error = (cuLaunchKernelExHandle == NULL);").replace(
        lookup,
        f"PyGILState_STATE state = PyGILState_Ensure();\n      {lookup}\n"
        "      PyGILState_Release(state);\n      if (!cuLaunchKernelExHandle) return;",
    )


def configure_triton():
    """Apply narrowly scoped workarounds for the Windows 3.6 toolchain."""
    import sysconfig
    from tempfile import gettempdir

    import triton
    from triton import knobs
    from triton.backends.nvidia import driver

    # The Windows CRT returns paths in the active code page. libtriton
    # decodes them as UTF-8, including during cache.scope() snapshot/restore.
    # Read only affected paths through the wide environment. Keeping the
    # descriptors intact also preserves explicit overrides and later changes.
    getenv = knobs.getenv
    if triton.__version__ == "3.6.0" and not getattr(getenv, "_sdv_win32", False):
        paths = frozenset(("TRITON_HOME", "TRITON_CACHE_DIR", "TRITON_DUMP_DIR", "TRITON_OVERRIDE_DIR"))

        @wraps(getenv)
        def wide_getenv(key, *args, **kwargs):
            if key in paths:
                value = os.environ.get(key)
                if value is not None and not value.isascii():
                    return value
            return getenv(key, *args, **kwargs)

        wide_getenv._sdv_win32 = True
        knobs.getenv = wide_getenv

    original = driver.make_launcher
    if triton.__version__ == "3.6.0" and not getattr(original, "_sdv_win32", False):
        @wraps(original)
        def launcher(*args, **kwargs):
            return _windows_launcher(original(*args, **kwargs))

        launcher._sdv_win32 = True
        driver.make_launcher = launcher

    if knobs.build.impl is not None or os.environ.get("CC"):
        return
    build_paths = (triton.__file__, sysconfig.get_path("include"), gettempdir())
    if all(path.isascii() for path in build_paths):
        return
    from triton.runtime.build import get_cc

    if Path(get_cc()) == Path(triton.__file__).parent / "runtime/tcc/tcc.exe":
        knobs.build.impl = _build_triton_extension


def _build_triton_extension(name, src, srcdir, library_dirs, include_dirs, libraries):
    """Compile Triton's Windows driver and launchers inside their private temp dir."""
    import sysconfig
    from tempfile import TemporaryDirectory

    from triton import knobs
    from triton.runtime.build import get_cc
    from triton.windows_utils import find_python, get_8dot3_short_path

    tcc = Path(get_cc())
    target = Path(srcdir) / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    version = sysconfig.get_python_version().replace(".", "")
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        version += "t"
    with TemporaryDirectory(dir=srcdir) as temp:
        work = Path(temp)
        copyfile(src, work / "source.c")
        flags = _tcc_root(tcc, work)
        headers = Path(sysconfig.get_path("include"))
        if not str(headers).isascii():
            copytree(headers, work / "python")
            headers = Path("python")
        # Use local copies for the two non-system headers required by the
        # NVIDIA backend. TinyCC already ships CUDA and Python import tables.
        for folder in include_dirs:
            header = Path(folder) / "cuda.h"
            if header.is_file():
                copyfile(header, work / "cuda.h")
                break
        includes = [*include_dirs, srcdir, *knobs.build.backend_dirs]
        command = [
            str(tcc), *flags, "source.c", "-O3", "-shared", "-o", "module.pyd",
            "-D_Py_USE_GCC_BUILTIN_ATOMICS", "-I.", f"-I{headers}",
            *(f"-I{get_8dot3_short_path(d)}" for d in includes if d),
            *(f"-L{get_8dot3_short_path(d)}" for d in [*library_dirs, *find_python()] if d),
            *(f"-l{lib}" for lib in libraries), f"-lpython{version}",
        ]
        subprocess.run(command, cwd=work, check=True)
        (work / "module.pyd").replace(target)
    return str(target)


def linux_source_digest(source):
    data = source.read_bytes()
    for name in ("_cuda_cache.h", "_cuda_market.h", "_cuda_pipeline.h"):
        if f'#include "{name}"'.encode() in data:
            data += source.with_name(name).read_bytes()
    return sha256(data).hexdigest()


def linux_worker(source, include, directory):
    """Use the kit's worker only when it matches the package's C source."""
    binary = source.with_name("_cuda_worker.linux-x86_64")
    digest = binary.with_name(binary.name + ".sha256")
    if binary.exists() or digest.exists():
        try:
            image = binary.read_bytes()
            hashes = digest.read_text(encoding="ascii").split()
        except (OSError, UnicodeError) as exc:
            raise RuntimeError("Incomplete Linux worker. Reinstall the Sandevistan Windows kit.") from exc
        if hashes != [linux_source_digest(source), sha256(image).hexdigest()]:
            raise RuntimeError("Linux worker checksum mismatch. Reinstall the Sandevistan Windows kit.")
        return image
    return build_linux_worker(source, include, directory)


def build_linux_worker(source, include, directory):
    """Cross-build an x86-64 glibc worker without WSL or a Linux CUDA SDK."""
    try:
        import ziglang
    except ImportError as exc:
        raise RuntimeError(
            'Windows controllers targeting Linux or WSL need the linux-workers extra. '
            'Install "sandevistan[linux-workers]" or run python -m pip install ziglang==0.14.1.'
        ) from exc

    zig = Path(ziglang.__file__).with_name("zig.exe" if os.name == "nt" else "zig")
    cc = [str(zig), "cc", "-target", "x86_64-linux-gnu.2.17"]
    # As with a CUDA SDK stub library, this DSO is for the linker only. All
    # required Driver API symbols must exist in the triton-windows export map.
    # Send only the executable. Its loader resolves libcuda.so.1 on the target.
    definitions = include.parents[2] / "runtime/tcc/lib/cuda.def"
    exports = re.findall(r"^\s*(cu[A-Z]\w*)\s*$", definitions.read_text(encoding="ascii"), re.MULTILINE)
    if "cuInit" not in exports:
        raise RuntimeError("Missing NVIDIA driver exports in triton-windows")
    (directory / "imports.c").write_text(
        "".join(f"void {name}(void) {{}}\n" for name in exports), encoding="ascii",
    )
    (directory / "worker.c").write_bytes(source.read_bytes())
    for name in ("_cuda_cache.h", "_cuda_market.h", "_cuda_pipeline.h"):
        copyfile(source.with_name(name), directory / name)
    (directory / "cuda.h").write_bytes((include / "cuda.h").read_bytes())
    try:
        for args in (
            ["-shared", "-nostdlib", "-o", "libcuda.so.1", "imports.c"],
            ["-O2", "-s", "-I.", "worker.c", "libcuda.so.1", "-ldl", "-pthread", "-o", "worker"],
        ):
            subprocess.run([*cc, *args], cwd=directory, check=True, capture_output=True,
                           text=True, errors="replace")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Cannot cross-compile the Linux CUDA worker. Check ziglang and triton-windows. "
            + (getattr(exc, "stderr", "") or str(exc))
        ) from exc
    return (directory / "worker").read_bytes()


def build_worker(source, include, directory):
    """Resolve the CUDA driver imports selected by the installed cuda.h."""
    # A user-local MinGW toolchain can live next to the venv's interpreter.
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([os.path.dirname(sys.executable), *os.get_exec_path()])

    def run(tool, *args):
        return subprocess.run(
            ["x86_64-w64-mingw32-" + tool, *args], cwd=directory, env=env,
            capture_output=True, check=True, text=True,
        ).stdout

    try:
        run("gcc", "-std=c11", "-O2", "-Wall", "-Wextra", f"-I{include}",
            "-c", str(source), "-o", "worker.o")
        # Windows exports the versioned Driver API from nvcuda.dll. Construct
        # the import library locally without requiring a Windows CUDA SDK.
        symbols = run("nm", "-u", "worker.o")
        imports = re.findall(r"^\s*U (cu[A-Z]\w*)$", symbols, re.MULTILINE)
        if "cuInit" not in imports:
            raise RuntimeError("Cannot determine the Windows worker's NVIDIA driver imports")
        (directory / "nvcuda.def").write_text("LIBRARY nvcuda.dll\nEXPORTS\n" + "\n".join(imports) + "\n")
        run("dlltool", "-d", "nvcuda.def", "-l", "nvcuda.a")
        run("gcc", "worker.o", "nvcuda.a", "-static-libgcc", "-s",
            "-Wl,--no-insert-timestamp", "-o", "worker.exe")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Cannot cross-compile the Windows CUDA worker. Check MinGW-w64 x86-64 GCC, "
            "binutils and Triton's cuda.h on the Linux controller. " + (getattr(exc, "stderr", "") or str(exc))
        ) from exc
    return (directory / "worker.exe").read_bytes()


def bootstrap(size, *, digest=None):
    """Start a native worker via Windows OpenSSH's default cmd.exe shell.

    Only the length and optional controller-computed SHA-256 enter the command.
    PowerShell reads exactly the executable. The child then inherits the raw
    handles so neither PowerShell nor a text pipeline sees CUDA frames.
    """
    if type(size) is not int or size <= 0:
        raise ValueError("Invalid CUDA worker length")
    if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid CUDA worker digest")
    # A disconnected OpenSSH client can leave the Windows stdin handle
    # open indefinitely. Bound idle reads while holding the publication mutex.
    setup = f"""
        $ErrorActionPreference='Stop';
        $out=[Console]::OpenStandardOutput();
        function Signal($msg) {{
            $out.Write([Text.Encoding]::ASCII.GetBytes($msg),0,8); $out.Flush()
        }};
        function Receive($name) {{
            $f=[IO.File]::Open($name,'CreateNew','Write','None');
            try {{
                $src=[Console]::OpenStandardInput(); $left={size}; $buf=New-Object byte[] 65536;
                while ($left -gt 0) {{
                    $read=$src.ReadAsync($buf,0,[Math]::Min($left,$buf.Length));
                    if (!$read.Wait(30000)) {{ throw 'CUDA worker upload timed out' }};
                    $n=$read.Result;
                    if ($n -le 0) {{ throw 'Truncated CUDA worker' }};
                    $f.Write($buf,0,$n); $left-=$n
                }}
            }} finally {{ $f.Dispose() }}
        }};
        $tmp='sdv-'+[guid]::NewGuid().ToString('N')+'.exe';
    """
    if digest is None:
        prepare = "$path=[IO.Path]::Combine([IO.Path]::GetTempPath(),$tmp); Receive $path;"
        cleanup = "if ($path) { [IO.File]::Delete($path) }"
    else:
        # Concurrent GPU sessions may start on an empty cache. Serialize just
        # publication, then hold a read-only handle across process creation.
        prepare = f"$hash='{digest}';" + r"""
            function CheckPath($p) {
                if ([IO.File]::GetAttributes($p) -band [IO.FileAttributes]::ReparsePoint) {
                    throw 'Unsafe CUDA worker path'
                }
            };
            function Verified($p) {
                if (![IO.File]::Exists($p)) { return };
                CheckPath $p;
                $f=[IO.File]::Open($p,'Open','Read','Read');
                $sha=[Security.Cryptography.SHA256]::Create();
                try {
                    $hex=[BitConverter]::ToString($sha.ComputeHash($f)).Replace('-','');
                    if ($hex -eq $hash) { return $f }
                } finally { $sha.Dispose() };
                $f.Dispose()
            };
            $dir=$env:LOCALAPPDATA;
            if ($dir -notmatch '^[A-Za-z]:\\') { throw 'Invalid LocalAppData' };
            CheckPath $dir;
            foreach ($part in 'Sandevistan','workers-v1') {
                $dir=[IO.Path]::Combine($dir,$part);
                [void][IO.Directory]::CreateDirectory($dir); CheckPath $dir
            };
            $path=[IO.Path]::Combine($dir,'worker-'+$hash+'.exe');
            $part=[IO.Path]::Combine($dir,$tmp);
            $mutex=New-Object Threading.Mutex($false,('Local\sdv-'+$hash));
            try { $held=$mutex.WaitOne(30000) } catch [Threading.AbandonedMutexException] { $held=$true };
            if (!$held) { throw 'CUDA worker cache busy' };
            try {
                $verified=Verified $path;
                if ($verified) { Signal SDVREUSE } else {
                    Signal SDVWRITE; Receive $part;
                    $check=Verified $part;
                    if (!$check) { throw 'CUDA worker checksum mismatch' };
                    $check.Dispose();
                    if ([IO.File]::Exists($path)) { [IO.File]::Delete($path) };
                    [IO.File]::Move($part,$path);
                    $verified=Verified $path;
                    if (!$verified) { throw 'Invalid CUDA worker' }
                }
            } finally { $mutex.ReleaseMutex(); $mutex.Dispose(); [IO.File]::Delete($part) };
        """
        cleanup = "if ($verified) { $verified.Dispose() }"
    launch = """
        $info=New-Object Diagnostics.ProcessStartInfo;
        $info.FileName=$path; $info.UseShellExecute=$false;
        $proc=[Diagnostics.Process]::Start($info);
        Signal SDVBOOT1;
        $proc.WaitForExit(); $code=$proc.ExitCode; $proc.Dispose()
    """
    script = " ".join((setup + "try { " + prepare + launch + "} finally { " +
                       cleanup + " }; exit $code").split())
    return f'powershell.exe -NoLogo -NoProfile -NonInteractive -Command "{script}"'
