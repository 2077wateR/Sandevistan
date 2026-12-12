"""One isolated GPU job. JSON lines are also the SSH worker protocol."""

import json
import sys

from .engine import evaluate


def send(**data):
    line = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    sys.stdout.buffer.write(line.encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def main():
    request = json.load(sys.stdin.buffer)
    try:
        ordinal = request["ordinal"]
        if request.get("uuid"):
            import torch

            ids = [
                str(getattr(torch.cuda.get_device_properties(i), "uuid", ""))
                for i in range(torch.cuda.device_count())
            ]
            if request["uuid"] not in ids:
                raise ValueError("CUDA 设备列表已变化，请重新检测并选择显卡")
            ordinal = ids.index(request["uuid"])

        def progress(done, total, message):
            send(done=done, total=total, message=message)

        result = evaluate(request["config"], ordinal, progress, package=request.get("package"))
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
