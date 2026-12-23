"""NI-USRP C ABI, verified against the user's NI-USRP 25.3.1 headers.

Source: ni-usrp-runtime-core package, EXTC_USRPH / EXTC_USRPTYPH.
Driver binaries are deliberately not redistributed. No firmware is modified.
"""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import os
import struct
import time

import numpy as np

from .dsp import WaveformStream


class RadioError(RuntimeError):
    pass


class Timestamp(C.Structure):
    _pack_ = 8
    _fields_ = [("wholeSeconds", C.c_int64), ("fractionalSeconds", C.c_double)]


class ComplexDouble(C.Structure):
    _pack_ = 8
    _fields_ = [("real", C.c_double), ("imaginary", C.c_double)]


class DeviceInfo(C.Structure):
    _pack_ = 8
    _fields_ = [('address',C.c_char*128),('serial',C.c_char*128),('model',C.c_char*128)]


def find_ni_driver():
    if os.name != "nt":
        return None
    candidate = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "niusrp2.dll"
    return str(candidate) if candidate.is_file() else None


def load_ni_library(dll_path=None):
    if os.name != "nt" or struct.calcsize("P") != 8:
        raise RadioError("NI接口需要64位Windows和64位NI-USRP驱动")
    path=dll_path or find_ni_driver()
    if not path:
        raise RadioError("未找到niusrp2.dll。请安装64位NI-USRP运行环境，或选择驱动DLL。")
    try:return C.WinDLL(str(Path(path).resolve()))
    except OSError as exc:raise RadioError(f"NI驱动或依赖DLL加载失败：{exc}") from exc


def discover_devices(dll_path=None, library=None):
    """NI discovery only: no streaming, session creation or RF transmission."""
    lib=library if library is not None else load_ni_library(dll_path)
    function=lib.niUSRP_FindDevices_Fast
    function.argtypes=[C.c_int32,C.POINTER(DeviceInfo),C.POINTER(C.c_int32)]
    function.restype=C.c_int32
    devices=(DeviceInfo*32)()
    count=C.c_int32()
    status=function(32,devices,C.byref(count))
    if status!=0:raise RadioError(f"NI设备发现失败，状态{status}")
    return [{'address':d.address.decode('utf-8',errors='replace'),
             'serial':d.serial.decode('utf-8',errors='replace')}
            for d in devices[:min(count.value,32)]]


class NIRadio:
    def __init__(self, role, device, dll_path=None, library=None, **_):
        if library is None:
            library=load_ni_library(dll_path)
        self.lib = library
        self.role = role
        self.device = device
        self.session = C.c_uint32()
        self.closed = False
        self.last_timestamp = None
        self._bind()
        function = self.lib.niUSRP_OpenTxSession if role == "tx" else self.lib.niUSRP_OpenRxSession
        self._check(function(device.encode("utf-8"), 0, C.byref(self.session)), "OpenSession")

    def _bind(self):
        u, p, d = C.c_uint32, C.c_char_p, C.c_double
        pd = C.POINTER(d)
        functions = {
            "niUSRP_OpenTxSession": [p, C.c_uint16, C.POINTER(u)],
            "niUSRP_OpenRxSession": [p, C.c_uint16, C.POINTER(u)],
            "niUSRP_CloseSession": [u], "niUSRP_Initiate": [u],
            "niUSRP_Abort": [u], "niUSRP_Commit": [u],
            "niUSRP_ConfigureSignal": [u, p, d, d, d, p, pd, pd, pd],
            "niUSRP_ConfigureNumberOfSamples": [u, C.c_uint16, C.c_int64],
            "niUSRP_FetchRxDataComplexDouble": [u, p, C.c_int64, d,
                C.POINTER(ComplexDouble), C.POINTER(C.c_int64), C.POINTER(Timestamp)],
            "niUSRP_WriteTxDataComplexDouble": [u, p, C.c_int64, d,
                C.POINTER(ComplexDouble), C.c_uint16],
            "niUSRP_GetError": [u, C.POINTER(C.c_int32), C.c_int32, p],
            "niUSRP_GetAttributeString": [u, p, u, C.c_int32, p],
        }
        for name, arguments in functions.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = C.c_int32

    def _check(self, status, operation):
        if status == 0:
            return
        code, buffer = C.c_int32(), C.create_string_buffer(4096)
        try:
            self.lib.niUSRP_GetError(self.session, C.byref(code), len(buffer), buffer)
            detail = buffer.value.decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        # Warnings include packet loss, underflow, overflow and sequence errors.
        # Treat all nonzero statuses as an invalid attempt, rather than hiding gaps.
        raise RadioError(f"NI {operation} 状态 {status}: {detail}")

    def configure(self, task, antenna):
        rate, carrier, gain = C.c_double(), C.c_double(), C.c_double()
        try:
            self._check(self.lib.niUSRP_ConfigureSignal(
                self.session, b"0", float(task["hardware_rate"]), float(task["carrier"]),
                float(task["gains"][self.role]), antenna.encode("ascii"),
                C.byref(rate), C.byref(carrier), C.byref(gain)), "ConfigureSignal")
            if not np.isclose(rate.value, task["hardware_rate"], rtol=0, atol=1e-6):
                raise RadioError(f"硬件速率被调整为{rate.value:g}，计划要求{task['hardware_rate']:g}")
            if abs(carrier.value-task["carrier"]) > 1:
                raise RadioError(f"载频实际值{carrier.value:g}与计划不符")
        except Exception:
            self.close()
            raise
        self.rate = rate.value
        return {"backend": "ni", "device": self.device, "antenna": antenna,
                "actual_rate": rate.value, "actual_carrier": carrier.value,
                "actual_gain": gain.value,
                "driver_version": self.text_attribute(1150000+0x100),
                "device_model": self.text_attribute(1150000+0x101),
                "firmware_version": self.text_attribute(1150000+0x102),
                "fpga_version": self.text_attribute(1150000+0x104)}

    def text_attribute(self, attribute):
        buffer=C.create_string_buffer(512)
        status=self.lib.niUSRP_GetAttributeString(self.session,b'0',attribute,len(buffer),buffer)
        return buffer.value.decode('utf-8',errors='replace') if status==0 else f'unavailable (NI status {status})'

    def start_rx(self, total):
        self._check(self.lib.niUSRP_ConfigureNumberOfSamples(self.session,
            int(total is not None), int(total) if total is not None else 32768), "ConfigureNumberOfSamples")
        self._check(self.lib.niUSRP_Initiate(self.session), "Initiate")

    def receive(self, count, stop):
        if stop.is_set():
            raise InterruptedError("采集已停止")
        data = np.empty(count, dtype=np.complex128)
        returned, stamp = C.c_int64(), Timestamp()
        status = self.lib.niUSRP_FetchRxDataComplexDouble(
            self.session, b"0", count, 1.0, data.ctypes.data_as(C.POINTER(ComplexDouble)),
            C.byref(returned), C.byref(stamp))
        self._check(status, "FetchRxData")
        if not 0 < returned.value <= count:
            raise RadioError(f"接收返回异常点数：{returned.value}")
        timestamp = stamp.wholeSeconds + stamp.fractionalSeconds
        # Compare whole/fractional components separately to avoid epoch precision loss.
        if self.last_timestamp:
            previous, previous_count, previous_rate = self.last_timestamp
            elapsed = ((stamp.wholeSeconds-previous.wholeSeconds)
                       + stamp.fractionalSeconds-previous.fractionalSeconds)
            if abs(elapsed-previous_count/previous_rate) > 1.5/previous_rate:
                raise RadioError("接收时间戳不连续，当前采集作废")
        self.last_timestamp = (stamp, returned.value, self.rate)
        return data[:returned.value], timestamp

    def write(self, data, end=False):
        data = np.ascontiguousarray(data, dtype=np.complex128)
        self._check(self.lib.niUSRP_WriteTxDataComplexDouble(
            self.session, b"0", len(data), 1.0,
            data.ctypes.data_as(C.POINTER(ComplexDouble)), int(end)), "WriteTxData")

    def close(self):
        if self.closed:
            return
        if self.session.value:
            if self.role == "rx":
                self.lib.niUSRP_Abort(self.session)
            self._check(self.lib.niUSRP_CloseSession(self.session), "CloseSession")
            self.session.value = 0
        self.closed = True


class SimulationRadio:
    def __init__(self, role, device="simulation", seed=1, speed=1.0, **_):
        self.role, self.device, self.seed, self.speed = role, device, seed, speed
        self.closed, self.index = False, 0
        self.rng = np.random.default_rng(seed+71)

    def configure(self, task, antenna):
        self.task = task
        self.rate = task["hardware_rate"]
        if self.role == "rx":
            self.source = WaveformStream(task, self.seed)
            self.source.read(max(1024,task['filter_span']*task['sps']*10))
        return {"backend": "simulation", "device": "SIMULATED", "antenna": antenna,
                "actual_rate": self.rate, "actual_carrier": task["carrier"],
                "actual_gain": task["gains"][self.role], "simulated": True}

    def start_rx(self, total):
        self.started = time.time()

    def receive(self, count, stop):
        if stop.wait(count/self.rate/max(self.speed, .01)):
            raise InterruptedError("仿真采集已停止")
        data = self.source.read(count)
        time_axis = (np.arange(count)+self.index)/self.rate
        data = 0.35*data*np.exp(1j*(0.25+2*np.pi*3*time_axis))
        data += 0.002*(self.rng.standard_normal(count)+1j*self.rng.standard_normal(count))
        timestamp = self.started+self.index/self.rate
        self.index += count
        return data, timestamp

    def write(self, data, end=False):
        if not end:
            time.sleep(len(data)/self.rate/max(self.speed, .01))

    def close(self):
        self.closed = True


def create_radio(backend, role, **kwargs):
    if backend == "simulation":
        return SimulationRadio(role, **kwargs)
    if backend == "ni":
        return NIRadio(role, **kwargs)
    raise RadioError(f"未知后端：{backend}")
