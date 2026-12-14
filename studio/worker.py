"""One isolated GPU job. JSON lines are also the SSH worker protocol."""

import json
import sys

from .engine import evaluate


def send(**data):
    line = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    sys.stdout.buffer.write(line.encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def resolve_devices(request):
    ordinal = request["ordinal"]
    demo_ordinal = None
    if request.get("uuid") or request.get("demoUuid"):
        import torch

        ids = [
            str(getattr(torch.cuda.get_device_properties(i), "uuid", "")).lower()
            for i in range(torch.cuda.device_count())
        ]

        def resolve(key):
            identity = request[key].lower()
            if identity not in ids:
                raise ValueError("CUDA 设备列表已变化，请重新检测并选择显卡")
            return ids.index(identity)

        if request.get("uuid"):
            ordinal = resolve("uuid")
        if request.get("demoUuid"):
            demo_ordinal = resolve("demoUuid")
    return ordinal, demo_ordinal


def main(*, pull=None):
    try:
        request = json.loads(sys.stdin.buffer.readline()) if pull else json.load(sys.stdin.buffer)
        ordinal, demo_ordinal = resolve_devices(request)

        def progress(done, total, message):
            send(done=done, total=total, message=message)

        result = evaluate(
            request["config"],
            ordinal,
            progress,
            package=request.get("package"),
            shard=request.get("shard"),
            allocation=request.get("allocation"),
            pull=pull,
            demo_ordinal=demo_ordinal,
        )
        send(result=result)
    except (ValueError, FileNotFoundError, ModuleNotFoundError, KeyError) as exc:
        send(error=str(exc)[:400])
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            send(error="显存不足，请缩短回测时间或释放显存后重试")
        else:
            send(error="GPU 回测失败 · " + str(exc).split("\n")[0][:300])
        raise


if __name__ == "__main__":
    main()
