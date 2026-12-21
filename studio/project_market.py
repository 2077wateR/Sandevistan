"""Read-only market identity, also run over stdin by existing Studio installations."""

import hashlib
import inspect
import json
import sys

from studio import market


def identity(dataset):
    # Timestamps, paths and inodes are only meaningful on the controller.
    digest = hashlib.sha256()
    if dataset == "demo":
        recipe = [market.DEMO_SEED, market.DEMO_COUNT, inspect.getsource(market.demo)]
        digest.update(json.dumps(recipe).encode())
        digest.update(market.DEMO_DATES.tobytes())
    elif dataset == "daily":
        market.daily_data()  # Validate the trading calendar and close dimensions.
        for key in ("dates", "codes", *market.FIELDS, "tradable_mask"):
            path = market.DAILY / (key + ".npy")
            if not path.is_file():
                continue
            field = hashlib.sha256()
            with path.open("rb") as src:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    field.update(chunk)
            digest.update(key.encode("ascii") + field.digest())
    else:
        raise ValueError("unsupported dataset")
    return digest.hexdigest()


if __name__ == "__main__":
    try:
        print("SDV-MARKET", identity(sys.argv[1]))
    except (OSError, TypeError, ValueError, EOFError, IndexError):
        print("SDV-MISSING")
