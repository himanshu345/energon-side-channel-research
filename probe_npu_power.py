import ctypes
import os

os.environ["ZES_ENABLE_SYSMAN"] = "1"
ze = ctypes.CDLL("ze_loader.dll")

ze.zesInit.restype = ctypes.c_int
ze.zesInit.argtypes = [ctypes.c_int]
print("zesInit ->", ze.zesInit(0))

ze.zesDriverGet.restype = ctypes.c_int
ze.zesDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
ze.zesDeviceGet.restype = ctypes.c_int
ze.zesDeviceGet.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
ze.zesDeviceEnumPowerDomains.restype = ctypes.c_int
ze.zesDeviceEnumPowerDomains.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]

# zes_device_properties_t: large struct, but the first fields after stype/pNext
# are a ze_device_properties_t core struct whose 'name' field (char[256]) is
# what we care about. We over-allocate generously to be safe.
class DeviceProps(ctypes.Structure):
    _fields_ = [("raw", ctypes.c_byte * 1024)]

ze.zesDeviceGetProperties.restype = ctypes.c_int
ze.zesDeviceGetProperties.argtypes = [ctypes.c_void_p, ctypes.POINTER(DeviceProps)]

H = ctypes.c_void_p
count = ctypes.c_uint32(0)
ze.zesDriverGet(ctypes.byref(count), None)
print("driver count:", count.value)
drivers = (H * count.value)()
ze.zesDriverGet(ctypes.byref(count), drivers)

for di, drv in enumerate(drivers):
    dcount = ctypes.c_uint32(0)
    ze.zesDeviceGet(drv, ctypes.byref(dcount), None)
    print(f"driver[{di}] device count:", dcount.value)
    devices = (H * dcount.value)()
    ze.zesDeviceGet(drv, ctypes.byref(dcount), devices)

    for dvi, dev in enumerate(devices):
        props = DeviceProps()
        res = ze.zesDeviceGetProperties(dev, ctypes.byref(props))
        # ze_structure_type_t (4 bytes) + pNext ptr (8) + ze_device_properties_t.type (4, enum)
        # then uuid[16], then flags(4), then a bunch... name is at a known-ish offset
        # but easiest: just search the raw bytes for printable ASCII runs.
        raw = bytes(props.raw)
        text_runs = []
        cur = bytearray()
        for b in raw:
            if 32 <= b < 127:
                cur.append(b)
            else:
                if len(cur) >= 4:
                    text_runs.append(cur.decode())
                cur = bytearray()
        if len(cur) >= 4:
            text_runs.append(cur.decode())
        print(f"  device[{dvi}] getProperties -> res={res}, strings={text_runs}")

        pcount = ctypes.c_uint32(0)
        res = ze.zesDeviceEnumPowerDomains(dev, ctypes.byref(pcount), None)
        print(f"  device[{dvi}] power domains -> res={res}, count={pcount.value}")
