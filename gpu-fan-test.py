
#!/usr/bin/env python3
import ctypes as C
import sys

nvml = C.CDLL("libnvidia-ml.so.1")

def setup(name, args):
    fn = getattr(nvml, name)
    fn.argtypes = args
    fn.restype = C.c_int
    return fn

init = setup("nvmlInit_v2", [])
shutdown = setup("nvmlShutdown", [])
get_handle = setup(
    "nvmlDeviceGetHandleByIndex_v2",
    [C.c_uint, C.POINTER(C.c_void_p)]
)
get_fan_count = setup(
    "nvmlDeviceGetNumFans",
    [C.c_void_p, C.POINTER(C.c_uint)]
)
get_fan_speed = setup(
    "nvmlDeviceGetFanSpeed_v2",
    [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
)
set_fan_speed = setup(
    "nvmlDeviceSetFanSpeed_v2",
    [C.c_void_p, C.c_uint, C.c_uint]
)
reset_fan = setup(
    "nvmlDeviceSetDefaultFanSpeed_v2",
    [C.c_void_p, C.c_uint]
)

def check(code):
    if code:
        raise RuntimeError(f"NVML error code: {code}")

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("status", "set", "auto"):
        print("Usage: gpu-fan-test.py status|set|auto [GPU] [SPEED]")
        sys.exit(1)

    mode = sys.argv[1]
    gpu_index = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    check(init())
    try:
        gpu = C.c_void_p()
        check(get_handle(gpu_index, C.byref(gpu)))

        count = C.c_uint()
        check(get_fan_count(gpu, C.byref(count)))
        print(f"GPU {gpu_index}: {count.value} fan channels")

        for fan in range(count.value):
            speed = C.c_uint()
            check(get_fan_speed(gpu, fan, C.byref(speed)))
            print(f"  Fan {fan}: {speed.value}%")

        if mode == "set":
            if len(sys.argv) < 4:
                raise ValueError("Specify speed")
            target = int(sys.argv[3])
            if not 80 <= target <= 100:
                raise ValueError("Test speed must be 80-100%")
            for fan in range(count.value):
                check(set_fan_speed(gpu, fan, target))
                print(f"  Fan {fan}: target {target}%")

        elif mode == "auto":
            for fan in range(count.value):
                check(reset_fan(gpu, fan))
                print(f"  Fan {fan}: automatic control restored")
    finally:
        shutdown()

if __name__ == "__main__":
    main()
