"""GPU jobs. Only the local single-device scheduler opts into repeated requests."""

import json
import os
import sys

from .engine import custom_selection, evaluate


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


def main(*, pull=None, line=None):
    try:
        if line is not None:
            request = json.loads(line)
            keys = {"config", "ordinal", "uuid"}
            if request.get("stream") is True and request.get("shard") == [0, 1]:
                keys.update(("stream", "shard"))
            if set(request) != keys or not request["uuid"]:
                raise ValueError("本机回测请求无效")
        else:
            request = json.loads(sys.stdin.buffer.readline()) if pull else json.load(sys.stdin.buffer)
        ordinal, demo_ordinal = resolve_devices(request)
        selection = custom_selection(request["config"])
        if selection is not None:
            send(selection=selection)
        streaming = request.get("stream") is True
        if streaming and pull is None and line is not None:
            from .guided_worker import pull

        binary = False
        if streaming:
            from . import stream_wire

            binary = os.environ.get(stream_wire.FORMAT_ENV) == stream_wire.FORMAT

        def emit(**data):
            if binary and "batch" in data:
                stream_wire.write_batch(sys.stdout.buffer, data["batch"])
            else:
                send(**data)

        def progress(done, total, message):
            send(done=done, total=total, message=message)

        prefetch = None
        if streaming and request.get("package") and request.get("prefetch") is True:
            from .guided_worker import prefetch

        result = evaluate(
            request["config"],
            ordinal,
            progress,
            package=request.get("package"),
            shard=request.get("shard"),
            allocation=request.get("allocation"),
            pull=pull,
            demo_ordinal=demo_ordinal,
            emit=emit if streaming else None,
            binary_curves=binary,
            prefetch=prefetch,
        )
        send(result=result)
        return True
    except (ValueError, FileNotFoundError, ModuleNotFoundError, KeyError) as exc:
        send(error=str(exc)[:400])
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            send(error="显存不足，请缩短回测时间或释放显存后重试")
        else:
            send(error="GPU 回测失败 · " + str(exc).split("\n")[0][:300])
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--persistent"]:
        # Return from main between requests so no result, input panel or
        # exception traceback is retained while waiting for the next job.
        for line in sys.stdin.buffer:
            if not main(line=line):
                break
            del line
    else:
        main()
