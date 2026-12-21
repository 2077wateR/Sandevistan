"""Disposable loopback server for the browser tests."""

import os
from tempfile import TemporaryDirectory


def main():
    with TemporaryDirectory(prefix="sdv-studio-e2e-") as tmp:
        os.environ["SDV_STUDIO_HOME"] = tmp
        os.environ.pop("SDV_AI_BASE_URL", None)
        from studio.server import serve

        serve(8798)


if __name__ == "__main__":
    main()
