#!/usr/bin/env python3
"""NVML-based fan controller for a single RTX 3090 (Wayland/Xorg independent)."""
import ctypes as C
import logging
import signal
import sys
import time

# GPU 1 UUID from `nvidia-settings -q gpus`; pin to UUID, not array index.
GPU_UUID = b"GPU-aa4fb088-d57c-2d4b-58fd-3a9a1d4dfec2"
INTERVAL = 2.0
LOG_INTERVAL = 30.0
MANUAL_ON_TEMP = 60  # enter manual control at >= 60 C
AUTO_BACK_TEMP = 53  # return firmware control at <= 53 C
SAFETY_TEMP = 83     # at this temperature demand 100%; not a hardware safety limit
# Temperature (C), fan target (%). Conservative starting profile for testing.
CURVE = [(53, 55), (60, 65), (65, 72), (70, 82), (75, 92), (80, 100), (83, 100)]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gpu-fan")
stop = False


def stopping(signum, _frame):
    global stop
    stop = True


def bind(lib, name, types):
    func = getattr(lib, name)
    func.argtypes = types
    func.restype = C.c_int
    return func


class NVML:
    def __init__(self):
        lib = C.CDLL("libnvidia-ml.so.1")
        self.init = bind(lib, "nvmlInit_v2", [])
        self.shutdown = bind(lib, "nvmlShutdown", [])
        self.get_handle = bind(lib, "nvmlDeviceGetHandleByUUID", [C.c_char_p, C.POINTER(C.c_void_p)])
        self.num_fans = bind(lib, "nvmlDeviceGetNumFans", [C.c_void_p, C.POINTER(C.c_uint)])
        self.get_temp = bind(lib, "nvmlDeviceGetTemperature", [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)])
        self.get_speed = bind(lib, "nvmlDeviceGetFanSpeed_v2", [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)])
        self.set_speed = bind(lib, "nvmlDeviceSetFanSpeed_v2", [C.c_void_p, C.c_uint, C.c_uint])
        self.set_auto = bind(lib, "nvmlDeviceSetDefaultFanSpeed_v2", [C.c_void_p, C.c_uint])
        self.check(self.init(), "nvmlInit_v2")
        self.gpu = C.c_void_p()
        try:
            self.check(self.get_handle(GPU_UUID, C.byref(self.gpu)), "find GPU UUID")
            n = C.c_uint()
            self.check(self.num_fans(self.gpu, C.byref(n)), "num fans")
            self.fans = n.value
            if not 1 <= self.fans <= 8:
                raise RuntimeError(f"Unreasonable fan count: {self.fans}")
        except BaseException:
            self.shutdown()
            raise

    @staticmethod
    def check(rc, operation):
        if rc:
            raise RuntimeError(f"{operation}: NVML error {rc}")

    def temperature(self):
        out = C.c_uint()
        self.check(self.get_temp(self.gpu, 0, C.byref(out)), "read temperature")
        if not 0 < out.value < 120:
            raise RuntimeError(f"Implausible temperature: {out.value}")
        return out.value

    def speeds(self):
        result = []
        for fan in range(self.fans):
            out = C.c_uint()
            self.check(self.get_speed(self.gpu, fan, C.byref(out)), f"read fan {fan}")
            result.append(out.value)
        return result

    def target(self, speed):
        for fan in range(self.fans):
            self.check(self.set_speed(self.gpu, fan, speed), f"set fan {fan} to {speed}%")

    def automatic(self):
        errors = []
        for fan in range(self.fans):
            try:
                self.check(self.set_auto(self.gpu, fan), f"reset fan {fan}")
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError("; ".join(errors))

    def close(self):
        self.shutdown()


def curve_speed(temp):
    if temp >= SAFETY_TEMP:
        return 100
    if temp <= CURVE[0][0]:
        return CURVE[0][1]
    for (ta, sa), (tb, sb) in zip(CURVE, CURVE[1:]):
        if temp <= tb:
            return round(sa + (sb - sa) * (temp - ta) / (tb - ta))
    return 100


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("run", "reset", "status"):
        print("Usage: fanctl.py {run|reset|status}", file=sys.stderr)
        return 2
    mode = sys.argv[1]
    nvml = NVML()
    try:
        if mode == "reset":
            nvml.automatic()
            log.info("Restored automatic fan control for %s", GPU_UUID.decode())
            return 0
        if mode == "status":
            print(f"{GPU_UUID.decode()} temperature={nvml.temperature()}C speeds={nvml.speeds()}%")
            return 0

        signal.signal(signal.SIGTERM, stopping)
        signal.signal(signal.SIGINT, stopping)
        log.info("Starting controller for %s (%d fan channels)", GPU_UUID.decode(), nvml.fans)
        manual = False
        last_target = None
        last_log = 0.0
        while not stop:
            temp = nvml.temperature()
            if not manual and temp >= MANUAL_ON_TEMP:
                manual = True
                log.info("Manual fan curve enabled at %dC", temp)
            if manual and temp <= AUTO_BACK_TEMP:
                nvml.automatic()
                manual = False
                last_target = None
                log.info("Returned to automatic control at %dC", temp)
            if manual:
                target = curve_speed(temp)
                if target != last_target:
                    nvml.target(target)
                    last_target = target
            now = time.monotonic()
            if now - last_log >= LOG_INTERVAL:
                log.info("temp=%dC mode=%s target=%s actual=%s", temp,
                         "manual" if manual else "auto", last_target, nvml.speeds())
                last_log = now
            time.sleep(INTERVAL)
        return 0
    finally:
        # Also systemd ExecStopPost handles abrupt termination (e.g. SIGKILL).
        try:
            nvml.automatic()
            log.info("Automatic fan control restored")
        except Exception:
            log.exception("CRITICAL: failed to restore automatic fan control")
        nvml.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log.exception("Fan controller failed")
        sys.exit(1)
