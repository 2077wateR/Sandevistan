"""Record backtest GPU readings independently of open browser tabs."""

import gzip
import json
import logging
import tempfile
from pathlib import Path
from threading import Event, Thread

from .records import file_lock

SUFFIX = ".gpu.gz"
logger = logging.getLogger(__name__)


def _percentage(value):
    return value if type(value) in (int, float) and 0 <= value <= 100 else None


def _read(base):
    try:
        with gzip.open(base.with_suffix(SUFFIX), "rt", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError):
        logger.warning("Cannot read GPU history for %s", base.name, exc_info=True)
        return None


def report(base):
    with file_lock:
        if not (base.with_suffix(".sqlite").is_file() or (
            base.with_suffix(".json").is_file() and base.with_suffix(".gz").is_file()
        )):
            raise FileNotFoundError(base)
        history = _read(base)
    if history:
        for card in history["cards"]:
            card.pop("key", None)
    return history


class Capture:
    def __init__(self, started_at, targets, sample):
        self.started_at = self.at = started_at
        self.targets = targets
        self.sample = sample
        self.cards = [
            {"key": [node.get("id") if node else None, ordinal, uuid],
             "node": node["name"] if node else None, "ordinal": ordinal, "points": []}
            for node, ordinal, uuid in targets
        ]
        self.gaps = [False] * len(targets)
        self.stop_requested = Event()
        self.thread = Thread(target=self._poll, daemon=True, name="studio-gpu-history")

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_requested.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=1)
        return not self.thread.is_alive()

    def _poll(self):
        while not self.stop_requested.is_set():
            try:
                snapshot = self.sample(self.targets, self.started_at)
                if snapshot is None or self.stop_requested.is_set():
                    return
                self._append(snapshot)
            except (OSError, RuntimeError, KeyError, TypeError, ValueError):
                logger.warning("Cannot sample backtest GPU history", exc_info=True)
            if self.stop_requested.wait(0.5):
                return

    def _append(self, snapshot):
        self.at = snapshot["at"]
        for i, (card, current) in enumerate(zip(self.cards, snapshot["cards"], strict=True)):
            reading = current["reading"]
            if reading is None:
                self.gaps[i] = bool(card["points"])
                continue
            at = reading["sampledAt"]
            points = card["points"]
            if at < self.started_at or (points and at <= points[-1]["at"]):
                continue
            used, total = reading["used"], reading["total"]
            load = _percentage(reading["utilization"])
            memory = _percentage(used / total * 100) if used is not None and total and total > 0 else None
            point = {"at": at}
            if load is not None:
                point["load"] = load
            if memory is not None:
                point["memory"] = memory
            if len(point) == 1:
                self.gaps[i] = bool(points)
                continue
            if self.gaps[i]:
                point["breakBefore"] = True
            points.append(point)
            self.gaps[i] = False

    def save(self, base):
        if not self.stop():
            logger.warning("GPU history capture did not stop for %s", base.name)
            return
        present = [card for card in self.cards if card["points"]]
        if not present:
            return
        try:
            with file_lock:
                self._save(base, present)
        except (OSError, ValueError, TypeError, KeyError):
            logger.warning("Cannot save GPU history for %s", base.name, exc_info=True)

    def _save(self, base, present):
        previous = _read(base)
        cards = {tuple(c["key"]): c for c in previous["cards"]} if previous else {}
        for card in present:
            prior = cards.get(tuple(card["key"]))
            if prior:
                points = [point for point in card["points"] if point["at"] > prior["points"][-1]["at"]]
                if points:
                    points[0]["breakBefore"] = True
                    prior["points"].extend(points)
            else:
                cards[tuple(card["key"])] = card
        history = {
            "id": base.name, "startedAt": previous["startedAt"] if previous else self.started_at,
            "at": max(self.at, previous["at"]) if previous else self.at, "cards": list(cards.values()),
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=base.parent, delete=False) as output:
                temporary = Path(output.name)
                with gzip.GzipFile(fileobj=output, mode="wb", compresslevel=3) as packed:
                    content = json.dumps(history, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    packed.write(content.encode())
            temporary.replace(base.with_suffix(SUFFIX))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
