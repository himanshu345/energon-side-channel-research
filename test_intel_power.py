"""
Quick probe: does the Level Zero Sysman API expose a power/energy domain
for this Intel GPU? This is the Intel equivalent check to "does pynvml
work for this NVIDIA GPU".
"""
import ctypes
import os

os.environ["ZES_ENABLE_SYSMAN"] = "1"

ze = ctypes.CDLL("ze_loader.dll")

ze.zesInit.restype = ctypes.c_int
ze.zesInit.argtypes = [ctypes.c_int]
res = ze.zesInit(0)
print("zesInit ->", res)

ze.zesDriverGet.restype = ctypes.c_int
ze.zesDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

count = ctypes.c_uint32(0)
res = ze.zesDriverGet(ctypes.byref(count), None)
print("zesDriverGet (count) ->", res, "count =", count.value)

DriverHandle = ctypes.c_void_p
drivers = (DriverHandle * count.value)()
res = ze.zesDriverGet(ctypes.byref(count), drivers)
print("zesDriverGet (fill) ->", res)

ze.zesDeviceGet.restype = ctypes.c_int
ze.zesDeviceGet.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

for di, drv in enumerate(drivers):
    dev_count = ctypes.c_uint32(0)
    res = ze.zesDeviceGet(drv, ctypes.byref(dev_count), None)
    print(f"driver[{di}] zesDeviceGet (count) ->", res, "count =", dev_count.value)

    DeviceHandle = ctypes.c_void_p
    devices = (DeviceHandle * dev_count.value)()
    res = ze.zesDeviceGet(drv, ctypes.byref(dev_count), devices)
    print(f"driver[{di}] zesDeviceGet (fill) ->", res)

    ze.zesDeviceEnumPowerDomains.restype = ctypes.c_int
    ze.zesDeviceEnumPowerDomains.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

    for dvi, dev in enumerate(devices):
        pwr_count = ctypes.c_uint32(0)
        res = ze.zesDeviceEnumPowerDomains(dev, ctypes.byref(pwr_count), None)
        print(f"  device[{dvi}] zesDeviceEnumPowerDomains (count) ->", res, "count =", pwr_count.value)

        if pwr_count.value > 0:
            PowerHandle = ctypes.c_void_p
            handles = (PowerHandle * pwr_count.value)()
            res = ze.zesDeviceEnumPowerDomains(dev, ctypes.byref(pwr_count), handles)
            print(f"  device[{dvi}] zesDeviceEnumPowerDomains (fill) ->", res)

            class EnergyCounter(ctypes.Structure):
                _fields_ = [("energy", ctypes.c_uint64), ("timestamp", ctypes.c_uint64)]

            ze.zesPowerGetEnergyCounter.restype = ctypes.c_int
            ze.zesPowerGetEnergyCounter.argtypes = [ctypes.c_void_p, ctypes.POINTER(EnergyCounter)]

            for hi, h in enumerate(handles):
                ec = EnergyCounter()
                res = ze.zesPowerGetEnergyCounter(h, ctypes.byref(ec))
                print(f"    power[{hi}] zesPowerGetEnergyCounter -> res={res}, "
                      f"energy_uJ={ec.energy}, timestamp_us={ec.timestamp}")
