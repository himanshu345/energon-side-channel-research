"""
Intel GPU power monitor using the Level Zero Sysman (zes) API.

This is the Intel-driver-level equivalent of NVIDIA's NVML
(nvmlDeviceGetPowerUsage) used by the Energon paper for nvidia-smi/pynvml
power sampling. Level Zero Sysman does not expose an instantaneous power
reading directly - instead it exposes a monotonically increasing energy
counter (microjoules) with a timestamp (microseconds). Instantaneous power
between two samples is derived as:

    P = (E2 - E1) / (t2 - t1)   [uJ / us == J/s == Watts]
"""

import ctypes
import os
import time
import threading


class _EnergyCounter(ctypes.Structure):
    _fields_ = [("energy", ctypes.c_uint64), ("timestamp", ctypes.c_uint64)]


class IntelPowerMonitor:
    def __init__(self, interval=0.05):
        os.environ.setdefault("ZES_ENABLE_SYSMAN", "1")
        self._ze = ctypes.CDLL("ze_loader.dll")
        self._setup_bindings()

        res = self._ze.zesInit(0)
        if res != 0:
            raise RuntimeError(f"zesInit failed: {res:#x}")

        self._power_handles = self._discover_power_handles()
        if not self._power_handles:
            raise RuntimeError("No power domains exposed by Level Zero Sysman on this GPU")

        self.interval = interval
        self.samples = []  # (timestamp_seconds, power_watts)
        self._stop = threading.Event()
        self._thread = None

    def _setup_bindings(self):
        ze = self._ze
        ze.zesInit.restype = ctypes.c_int
        ze.zesInit.argtypes = [ctypes.c_int]

        ze.zesDriverGet.restype = ctypes.c_int
        ze.zesDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

        ze.zesDeviceGet.restype = ctypes.c_int
        ze.zesDeviceGet.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

        ze.zesDeviceEnumPowerDomains.restype = ctypes.c_int
        ze.zesDeviceEnumPowerDomains.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

        ze.zesPowerGetEnergyCounter.restype = ctypes.c_int
        ze.zesPowerGetEnergyCounter.argtypes = [ctypes.c_void_p, ctypes.POINTER(_EnergyCounter)]

    def _discover_power_handles(self):
        ze = self._ze
        HandleArray = ctypes.c_void_p

        count = ctypes.c_uint32(0)
        ze.zesDriverGet(ctypes.byref(count), None)
        drivers = (HandleArray * count.value)()
        ze.zesDriverGet(ctypes.byref(count), drivers)

        handles = []
        for drv in drivers:
            dev_count = ctypes.c_uint32(0)
            ze.zesDeviceGet(drv, ctypes.byref(dev_count), None)
            devices = (HandleArray * dev_count.value)()
            ze.zesDeviceGet(drv, ctypes.byref(dev_count), devices)

            for dev in devices:
                pwr_count = ctypes.c_uint32(0)
                ze.zesDeviceEnumPowerDomains(dev, ctypes.byref(pwr_count), None)
                if pwr_count.value == 0:
                    continue
                pwr_handles = (HandleArray * pwr_count.value)()
                ze.zesDeviceEnumPowerDomains(dev, ctypes.byref(pwr_count), pwr_handles)
                handles.extend(pwr_handles)
        return handles

    def _read_energy_uj(self):
        total = 0
        ec = _EnergyCounter()
        for h in self._power_handles:
            res = self._ze.zesPowerGetEnergyCounter(h, ctypes.byref(ec))
            if res == 0:
                total += ec.energy
        return total

    def _run(self):
        prev_e = self._read_energy_uj()
        prev_t = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.interval)
            e = self._read_energy_uj()
            t = time.perf_counter()
            dt = t - prev_t
            if dt > 0 and e >= prev_e:
                power_w = (e - prev_e) / 1e6 / dt
                self.samples.append((t, power_w))
            prev_e, prev_t = e, t

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        return self.samples


if __name__ == "__main__":
    mon = IntelPowerMonitor(interval=0.05)
    mon.start()
    time.sleep(3)
    samples = mon.stop()
    print(f"Collected {len(samples)} samples")
    for ts, p in samples[:10]:
        print(f"  t={ts:.3f}  P={p:.3f} W")
    if samples:
        powers = [p for _, p in samples]
        print(f"mean={sum(powers)/len(powers):.3f} W, "
              f"min={min(powers):.3f} W, max={max(powers):.3f} W")
