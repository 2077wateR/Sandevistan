"""Read-only Linux fallback sent to python3 -I -B -S on stdin, without a remote install."""

import csv
import sys
from ctypes import CDLL, byref, c_int, c_size_t, create_string_buffer
from uuid import UUID


def check(status):
    if status:
        raise SystemExit(f"CUDA query failed ({status})")


def main():
    # Use the CUDA driver directly. NVML and the project venv may both be unavailable.
    cuda = CDLL("libcuda.so.1")
    check(cuda.cuInit(0))
    count = c_int()
    check(cuda.cuDeviceGetCount(byref(count)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for index in range(count.value):
        device, major, minor = c_int(), c_int(), c_int()
        name, identity, total = create_string_buffer(256), create_string_buffer(16), c_size_t()
        check(cuda.cuDeviceGet(byref(device), index))
        check(cuda.cuDeviceGetName(name, len(name), device))
        check(cuda.cuDeviceGetUuid_v2(identity, device))
        check(cuda.cuDeviceTotalMem_v2(byref(total), device))
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and MINOR.
        check(cuda.cuDeviceGetAttribute(byref(major), 75, device))
        check(cuda.cuDeviceGetAttribute(byref(minor), 76, device))
        # Match the nvidia-smi query and leave unavailable telemetry empty.
        writer.writerow([
            index, UUID(bytes=identity.raw), name.value.decode(), total.value // 2**20,
            "", "", "", "", f"{major.value}.{minor.value}",
        ])


if __name__ == "__main__":
    main()
