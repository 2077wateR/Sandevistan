"""Install the optional, pinned Chinese semantic model without modifying the host venv."""

import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .assistant import LOCAL, MODEL

SOURCE = "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/7999e1d3359715c523056ef9478215996d62a620/"
CHECKSUMS = {
    "config.json": "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a",
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "tokenizer_config.json": "e6f3b96db926a37d4039995fbf5ad17de158dfb8f6343d607e4dbaad18d75f5a",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
}


def checksum(path):
    h = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def install():
    MODEL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as stage:
        for name, expected in CHECKSUMS.items():
            path = MODEL / name
            if path.is_file() and checksum(path) == expected:
                continue
            print("下载并验证", name, flush=True)
            tmp = Path(stage) / name
            with urlopen(SOURCE + name, timeout=120) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if checksum(tmp) != expected:
                raise ValueError(f"{name} 的 SHA-256 不匹配")
            tmp.replace(path)
    target = LOCAL / "python"
    commands = (
        ["uv", "pip", "install", "--python", sys.executable]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install"]
    )
    packages = Path(__file__).with_name("requirements-ai.txt")
    # Resolve against existing torch dependencies first. Don't bring in another
    # torch build or replace the project's NumPy or CUDA libraries.
    sys.path.append(str(target))
    try:
        import transformers
        from transformers import AutoModel, AutoTokenizer

        if transformers.__version__ != "4.57.6" or not AutoModel or not AutoTokenizer:
            raise ImportError
    except ImportError:
        subprocess.run(
            [
                *commands,
                "--target",
                str(target),
                "--no-deps",
                "-r",
                str(packages),
                "certifi",
                "charset-normalizer",
                "idna",
                "urllib3",
            ],
            check=True,
        )
    print("本机模型已验证。请重启 Studio 后使用。")


if __name__ == "__main__":
    install()
