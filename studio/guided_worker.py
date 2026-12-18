"""Duplex JSON-lines worker. A separate entry point lets old remote projects
fail immediately instead of waiting for EOF on the controller's open pipe.
"""

import json
import sys

from .worker import main, send, serve


def pull(window):
    send(claim=window)
    return json.loads(sys.stdin.buffer.readline())


def prefetch(window):
    send(prefetch=window)
    return json.loads(sys.stdin.buffer.readline())


if __name__ == "__main__":
    if sys.argv[1:] == ["--persistent"]:
        serve(pull)
    else:
        main(pull=pull)
