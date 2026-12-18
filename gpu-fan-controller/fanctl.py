#!/usr/bin/env python3
"""NVML-based fan controller for all NVIDIA GPUs (Wayland/Xorg independent)."""
import ctypes as C
import logging
import signal
import sys
import time

INTERVAL = 2.0
LOG_INTERVAL = 30.0
MANUAL_ON_TEMP = 60  # enter manual control at >= 60 C
AUTO_BACK_TEMP = 53  # try to return firmware control at <= 53 C; if NVML
                     # answers NOT_SUPPORTED (e.g. non-root on GeForce), stay
                     # on the curve instead of crashing
SAFETY_TEMP = 83     # at this temperature demand 100%; not a hardware safety limit
NVML_NOT_SUPPORTED = 4
# Temperature (C), fan target (%). Conservative starting profile for testing.
# The same curve is applied to every managed GPU.
CURVE = [(53, 55), (60, 65), (65, 72), (70, 82), (72, 100), (83, 100)]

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


class FanUnsupported(RuntimeError):
    """Firmware fan control cannot be restored on this hardware."""


class NVML:
    def __init__(self):
        lib = C.CDLL("libnvidia-ml.so.1")
        self.init = bind(lib, "nvmlInit_v2", [])
        self.shutdown = bind(lib, "nvmlShutdown", [])
        self.count = bind(lib, "nvmlDeviceGetCount_v2", [C.POINTER(C.c_uint)])
        self.get_handle = bind(lib, "nvmlDeviceGetHandleByIndex_v2", [C.c_uint, C.POINTER(C.c_void_p)])
        self.get_uuid = bind(lib, "nvmlDeviceGetUUID", [C.c_void_p, C.c_char_p, C.c_uint])
        self.num_fans = bind(lib, "nvmlDeviceGetNumFans", [C.c_void_p, C.POINTER(C.c_uint)])
        self.get_temp = bind(lib, "nvmlDeviceGetTemperature", [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)])
        self.get_speed = bind(lib, "nvmlDeviceGetFanSpeed_v2", [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)])
        self.set_speed = bind(lib, "nvmlDeviceSetFanSpeed_v2", [C.c_void_p, C.c_uint, C.c_uint])
        self.set_auto = bind(lib, "nvmlDeviceSetDefaultFanSpeed_v2", [C.c_void_p, C.c_uint])
        self.check(self.init(), "nvmlInit_v2")

    @staticmethod
    def check(rc, operation):
        if rc:
            raise RuntimeError(f"{operation}: NVML error {rc}")

    def close(self):
        self.shutdown()


class GPU:
    """One NVIDIA GPU with its own manual/auto state; the curve is shared."""

    def __init__(self, nvml, index):
        self.nvml = nvml
        self.index = index
        self.handle = C.c_void_p()
        nvml.check(nvml.get_handle(index, C.byref(self.handle)), f"get handle for GPU {index}")
        buf = C.create_string_buffer(80)  # NVML_DEVICE_UUID_V2_BUFFER_SIZE
        nvml.check(nvml.get_uuid(self.handle, buf, C.c_uint(len(buf))), f"read UUID of GPU {index}")
        self.uuid = buf.value.decode()
        n = C.c_uint()
        nvml.check(nvml.num_fans(self.handle, C.byref(n)), f"num fans of GPU {index}")
        self.fans = n.value
        if not 1 <= self.fans <= 8:
            raise RuntimeError(f"GPU {index}: unreasonable fan count: {self.fans}")
        self.manual = False
        self.last_target = None
        self.unsupported_logged = False

    def temperature(self):
        out = C.c_uint()
        self.nvml.check(self.nvml.get_temp(self.handle, 0, C.byref(out)), f"read temperature of GPU {self.index}")
        if not 0 < out.value < 120:
            raise RuntimeError(f"GPU {self.index}: implausible temperature: {out.value}")
        return out.value

    def speeds(self):
        result = []
        for fan in range(self.fans):
            out = C.c_uint()
            self.nvml.check(self.nvml.get_speed(self.handle, fan, C.byref(out)), f"read fan {fan} of GPU {self.index}")
            result.append(out.value)
        return result

    def target(self, speed):
        for fan in range(self.fans):
            self.nvml.check(self.nvml.set_speed(self.handle, fan, speed),
                            f"set fan {fan} of GPU {self.index} to {speed}%")

    def automatic(self):
        for fan in range(self.fans):
            rc = self.nvml.set_auto(self.handle, fan)
            if rc == NVML_NOT_SUPPORTED:
                raise FanUnsupported(f"GPU {self.index}: firmware fan control not supported (NVML rc=4)")
            self.nvml.check(rc, f"reset fan {fan} of GPU {self.index}")

    def tick(self):
        """One control cycle; returns the current temperature."""
        temp = self.temperature()
        if not self.manual and temp >= MANUAL_ON_TEMP:
            self.manual = True
            log.info("gpu%d (%s) manual fan curve enabled at %dC", self.index, self.uuid, temp)
        if self.manual and temp <= AUTO_BACK_TEMP and not self.unsupported_logged:
            try:
                self.automatic()
            except FanUnsupported:
                if not self.unsupported_logged:
                    self.unsupported_logged = True
                    log.warning("gpu%d (%s): firmware fan control not supported, "
                                "staying on manual curve (floor %d%%)",
                                self.index, self.uuid, CURVE[0][1])
            else:
                self.manual = False
                self.last_target = None
                log.info("gpu%d (%s) returned to automatic control at %dC", self.index, self.uuid, temp)
        if self.manual:
            target = curve_speed(temp)
            if target != self.last_target:
                self.target(target)
                self.last_target = target
        return temp


def curve_speed(temp):
    if temp >= SAFETY_TEMP:
        return 100
    if temp <= CURVE[0][0]:
        return CURVE[0][1]
    for (ta, sa), (tb, sb) in zip(CURVE, CURVE[1:]):
        if temp <= tb:
            return round(sa + (sb - sa) * (temp - ta) / (tb - ta))
    return 100


def discover_gpus():
    nvml = NVML()
    try:
        n = C.c_uint()
        nvml.check(nvml.count(C.byref(n)), "nvmlDeviceGetCount_v2")
        gpus = []
        for index in range(n.value):
            try:
                gpus.append(GPU(nvml, index))
            except Exception:
                log.warning("Skipping GPU %d: no usable fan control", index, exc_info=True)
        if not gpus:
            raise RuntimeError("No NVIDIA GPUs with fan control found")
        log.info("Managing %d GPU(s): %s", len(gpus),
                 ", ".join(f"gpu{g.index}={g.uuid}" for g in gpus))
        return nvml, gpus
    except BaseException:
        nvml.close()
        raise


def restore_all(gpus):
    unsupported = []
    errors = []
    for gpu in gpus:
        try:
            gpu.automatic()
        except FanUnsupported:
            unsupported.append(f"gpu{gpu.index}")
        except Exception as exc:
            errors.append(f"gpu{gpu.index}: {exc}")
    if unsupported:
        log.warning("Firmware fan control not supported on %s (NVML rc=4); "
                    "fans remain on their last curve target", ", ".join(unsupported))
    if errors:
        log.critical("FAILED to restore automatic fan control: %s", "; ".join(errors))
    if not unsupported and not errors:
        log.info("Automatic fan control restored")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("run", "reset", "status"):
        print("Usage: fanctl.py {run|reset|status}", file=sys.stderr)
        return 2
    mode = sys.argv[1]
    nvml, gpus = discover_gpus()
    try:
        if mode == "reset":
            restore_all(gpus)
            return 0
        if mode == "status":
            for gpu in gpus:
                print(f"gpu{gpu.index} {gpu.uuid} temperature={gpu.temperature()}C speeds={gpu.speeds()}%")
            return 0

        signal.signal(signal.SIGTERM, stopping)
        signal.signal(signal.SIGINT, stopping)
        last_log = 0.0
        while not stop:
            temps = {}
            failed = 0
            for gpu in gpus:
                try:
                    temps[gpu.index] = gpu.tick()
                except Exception as exc:
                    failed += 1
                    log.error("gpu%d control cycle failed: %s", gpu.index, exc)
            if failed == len(gpus):
                raise RuntimeError(f"all {len(gpus)} GPUs failed in one cycle")
            now = time.monotonic()
            if now - last_log >= LOG_INTERVAL:
                for gpu in gpus:
                    if gpu.index not in temps:
                        continue
                    try:
                        log.info("gpu%d temp=%dC mode=%s target=%s actual=%s", gpu.index, temps[gpu.index],
                                 "manual" if gpu.manual else "auto", gpu.last_target, gpu.speeds())
                    except Exception as exc:
                        log.error("gpu%d status log failed: %s", gpu.index, exc)
                last_log = now
            time.sleep(INTERVAL)
        return 0
    finally:
        # status/reset already finished their work above; only the run loop
        # needs the safety net. Also systemd ExecStopPost handles abrupt
        # termination (e.g. SIGKILL).
        if mode == "run":
            restore_all(gpus)
        nvml.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log.exception("Fan controller failed")
        sys.exit(1)
