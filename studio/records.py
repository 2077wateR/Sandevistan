"""Local Studio records consist of an index and one or more companion files."""

import logging
import tempfile
from pathlib import Path
from threading import RLock

file_lock = RLock()
logger = logging.getLogger(__name__)


def remove_records(bases: list[Path], payload: str, *, optional: tuple[str, ...] = (), standalone=None):
    """Stage a validated selection on its own filesystem before discarding any file."""
    if not bases or len(set(bases)) != len(bases):
        raise ValueError("请求格式无效")
    with file_lock:
        files = []
        for base in bases:
            suffixes = (".json", payload, *optional)
            if standalone and base.with_suffix(standalone).is_file():
                suffixes = (standalone, *(standalone + s for s in ("-wal", "-shm")
                                           if base.with_suffix(standalone + s).is_file()), *optional)
            for suffix in suffixes:
                path = base.with_suffix(suffix)
                if suffix in optional and not path.exists():
                    continue
                if not path.is_file():
                    raise FileNotFoundError(path)
                files.append(path)

        staging = Path(tempfile.mkdtemp(dir=bases[0].parent, prefix=".remove-"))
        moved = []
        try:
            for path in files:
                path.replace(staging / path.name)
                moved.append(path)
        except OSError:
            # A failed restore must not block restoring other members of the selection.
            restored = True
            for path in reversed(moved):
                try:
                    (staging / path.name).replace(path)
                except OSError:
                    restored = False
                    logger.exception("Failed to restore %s from %s", path.name, staging)
            if restored:
                staging.rmdir()
            raise
        try:
            for path in moved:
                (staging / path.name).unlink()
            staging.rmdir()
        except OSError:
            # All records have left the catalog. Retrying must not delete a reimport.
            logger.exception("Could not purge deleted Studio files in %s", staging)
