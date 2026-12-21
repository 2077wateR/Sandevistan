"""Run one authenticated transfer outside Studio's long-lived HTTP process."""

import json
import sys

from . import market_sync, remote_package


def send(**event):
    print(json.dumps(event), flush=True)


def main():
    try:
        request = json.load(sys.stdin.buffer)
        with remote_package.session(request["package"]) as worker:
            result = market_sync.transfer(
                worker, request["slot"], request["action"], request["stamp"],
                lambda done, uploaded: send(done=done, uploaded=uploaded),
                dataset=request["dataset"],
            )
        send(result=result)
    except ValueError as exc:
        send(error=str(exc)[:300])
    except (OSError, RuntimeError, EOFError):
        send(error="行情操作失败，请检查数据目录、磁盘空间和节点连接")


if __name__ == "__main__":
    main()
