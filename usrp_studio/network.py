from __future__ import annotations

import hmac
from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import numpy as np

from .dsp import WaveformStream
from . import PROTOCOL_VERSION, __version__
from .plan import validate_task
from .radio import RadioError, create_radio, find_ni_driver, discover_devices


class TxWorker:
    def __init__(self, backend="simulation", device="192.168.10.10", antenna="TX1",
                 dll_path=None, lease_seconds=10, speed=1.0, factory=create_radio):
        self.backend, self.device, self.antenna = backend, device, antenna
        self.dll_path, self.lease_seconds, self.speed = dll_path, lease_seconds, speed
        self.factory = factory
        # NI sessions must outlive the HTTP thread that requests preparation.
        # On this NI-USRP Windows runtime, creator-thread exit causes VRT 1788.
        # Keep every TX driver call on one owner thread until confirmed close.
        self.device_executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix='ni-tx-owner')
                                if backend == 'ni' else None)
        self.lock = threading.RLock()
        # Lifecycle commands include their completion, not just the initial
        # state change. Heartbeats can still use the separate state lock.
        self.command_lock = threading.RLock()
        self.cancel, self.started, self.shutdown_event = threading.Event(), threading.Event(), threading.Event()
        self.thread = None
        self.radio = None
        self.task = None
        self.attempt = None
        self.state, self.error = "idle", ""
        self.last_heartbeat = time.monotonic()
        self.watchdog = threading.Thread(target=self._watch, daemon=True, name="tx-watchdog")
        self.watchdog.start()

    def _device_call(self, function, *args, **kwargs):
        if self.device_executor is None:
            return function(*args, **kwargs)
        return self.device_executor.submit(function, *args, **kwargs).result()

    def health(self):
        return {"backend": self.backend, "device": self.device, "antenna": self.antenna,
                "ni_driver_available": bool(self.dll_path or find_ni_driver()),
                "protocol": PROTOCOL_VERSION, "version": __version__, "role": "tx"}

    def device_status(self):
        # Only report presence of this worker's configured radio, never other devices.
        value=self.health()
        value["present"]=None
        if self.backend=="ni" and self.command_lock.acquire(blocking=False):
            try:
                if self._stop_confirmed() and not self.shutdown_event.is_set():
                    found=self._device_call(discover_devices,self.dll_path)
                    value["present"]=any(d["address"].strip()==self.device for d in found)
            finally:
                self.command_lock.release()
        return value

    def _stop_confirmed(self):
        return (not self.thread or not self.thread.is_alive()) and (
            self.radio is None or bool(getattr(self.radio, 'closed', False)))

    def status(self):
        with self.lock:
            return {**self.health(), "state": self.state, "error": self.error,
                    "task_id": self.task["task_id"] if self.task else None,
                    "task_hash": self.task["task_hash"] if self.task else None,
                    "attempt_id": self.attempt,
                    "stop_confirmed": self._stop_confirmed(),
                    "readback": getattr(self, "readback", None)}

    def _identity(self, body):
        if not self.task or body.get("attempt_id") != self.attempt or body.get("task_hash") != self.task.get("task_hash"):
            raise ValueError("指令不属于当前任务/尝试")

    def prepare(self, body):
        task, attempt = body["task"], body["attempt_id"]
        validate_task(task)
        if not isinstance(attempt, str) or not 8 <= len(attempt) <= 128:
            raise ValueError("尝试编号无效")
        with self.command_lock, self.lock:
            if self.shutdown_event.is_set():
                raise RuntimeError('工作端已关闭')
            if self.task and self.attempt == attempt:
                if self.task["task_hash"] != task["task_hash"]:
                    raise ValueError("同一尝试编号对应不同任务")
                return self.status()
            if ((self.thread and self.thread.is_alive())
                    or self.state in ("prepared", "transmitting", "starting", "stopping")):
                raise RuntimeError("工作端正处理其他任务，请先停止")
            if self.radio is not None and not getattr(self.radio, 'closed', False):
                raise RuntimeError('上次设备关闭尚未确认，请先停止工作端并检查设备')
            self.radio = None
            self.thread = None
            self.state, self.error = "preparing", ""
            self.task, self.attempt = task, attempt
            self.cancel.clear()
            self.started.clear()
            self.last_heartbeat = time.monotonic()
            try:
                self.radio = self._device_call(self.factory, self.backend, "tx", device=self.device,
                    dll_path=self.dll_path, seed=int(body["seed"]), speed=self.speed)
                self.readback = self._device_call(self.radio.configure, task, self.antenna)
                self.radio.rate = self.readback["actual_rate"]
                self.waveform_source = WaveformStream(task, int(body["seed"]))
                self.state = "prepared"
                self.last_heartbeat = time.monotonic()
            except Exception as exc:
                self.error, self.state = str(exc), "failed"
                if self.radio:
                    self._device_call(self.radio.close)
                raise
            return self.status()

    def heartbeat(self, body):
        with self.lock:
            if not self.task:
                raise ValueError("没有已准备的任务")
            self._identity(body)
            self.last_heartbeat = time.monotonic()
            return self.status()

    def start(self, body):
        with self.command_lock:
            with self.lock:
                if self.shutdown_event.is_set():
                    raise RuntimeError('工作端已关闭')
                self._identity(body)
                if self.state == "transmitting":
                    return self.status()
                if self.state != "prepared":
                    raise RuntimeError(f"工作端无法从{self.state}启动")
                self.state = "starting"
                self.last_heartbeat = time.monotonic()
                self.thread = threading.Thread(target=self._transmit,
                    args=(self.radio, self.waveform_source, self.task),
                    daemon=True, name="radio-transmit")
                self.thread.start()
            if not self.started.wait(4):
                self.stop(body)
                raise TimeoutError("发射启动未确认")
            status = self.status()
            if status["state"] != "transmitting":
                raise RuntimeError(status["error"] or "发射启动失败")
            return status

    def _transmit(self, radio, source, task):
        began = time.monotonic()
        try:
            while not self.cancel.is_set():
                # Multiple NI packet lengths; bounded write timeout permits stop.
                self._device_call(radio.write, source.read(32768))
                with self.lock:
                    if not self.cancel.is_set():
                        self.state = "transmitting"
                        self.started.set()
                if time.monotonic()-began > task["duration"] + 120:
                    raise TimeoutError("任务超过最大发射时限")
            self._device_call(radio.write, np.zeros(1024, dtype=np.complex128), end=True)
        except Exception as exc:
            with self.lock:
                self.state, self.error = "failed", str(exc)
                self.started.set()
        finally:
            try:
                self._device_call(radio.close)
            except Exception as exc:
                with self.lock:
                    self.state, self.error = "failed", str(exc)
            with self.lock:
                if self.state != "failed":
                    self.state = "stopped"
                self.started.set()

    def stop(self, body=None, reason=None):
        with self.command_lock:
            with self.lock:
                if body and self.task:
                    self._identity(body)
                self.cancel.set()
                thread = self.thread
                if thread and thread.is_alive() and self.state != 'failed':
                    self.state = 'stopping'
            try:
                if thread and thread.is_alive():
                    thread.join(4)
                    if thread.is_alive():
                        raise TimeoutError("发射线程尚未停止，禁止启动下一项")
                elif self.radio:
                    self._device_call(self.radio.close)
                if not self._stop_confirmed():
                    raise RadioError('设备关闭尚未确认，禁止启动下一项')
            except Exception as exc:
                with self.lock:
                    self.state, self.error = 'failed', '停止未确认：'+str(exc)
                raise
            with self.lock:
                if reason:
                    self.state, self.error = 'failed', reason+'，发射已停止'
                elif self.state != "failed":
                    self.state = "stopped"
                return self.status()

    def _watch(self):
        while not self.shutdown_event.wait(.2):
            with self.command_lock:
                with self.lock:
                    expired=(self.state in ("prepared", "starting", "transmitting")
                             and time.monotonic()-self.last_heartbeat > self.lease_seconds)
                if expired:
                    try:
                        self.stop(reason='控制连接心跳超时')
                    except Exception:
                        # stop() retains the unconfirmed state and original error.
                        pass

    def close(self):
        self.shutdown_event.set()
        try:
            self.stop()
        finally:
            self.watchdog.join(1)
            if self.device_executor is not None and self._stop_confirmed():
                self.device_executor.shutdown(wait=True)


class WorkerServer:
    def __init__(self, worker, host, port, token):
        if len(token) < 12:
            raise ValueError("连接密钥至少12个字符")
        self.worker, self.token = worker, token
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _respond(self, status, value):
                payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _auth(self):
                return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer "+owner.token)

            def do_GET(self):
                if not self._auth():
                    return self._respond(401, {"error": "连接密钥不匹配"})
                if self.path == "/health":
                    return self._respond(200, worker.health())
                if self.path == "/device-status":
                    try:return self._respond(200, worker.device_status())
                    except Exception as exc:return self._respond(503, {"error":str(exc)})
                if self.path == "/status":
                    return self._respond(200, worker.status())
                self._respond(404, {"error": "接口不存在"})

            def do_POST(self):
                if not self._auth():
                    return self._respond(401, {"error": "连接密钥不匹配"})
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 65536:
                        raise ValueError("消息大小无效")
                    self.connection.settimeout(5)
                    body = json.loads(self.rfile.read(size))
                    actions = {"/prepare": worker.prepare, "/start": worker.start,
                               "/heartbeat": worker.heartbeat, "/stop": worker.stop}
                    if self.path not in actions:
                        return self._respond(404, {"error": "接口不存在"})
                    self._respond(200, actions[self.path](body))
                except Exception as exc:
                    self._respond(409, {"error": str(exc)})

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True
        self.httpd = Server((host, port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="worker-http")

    def start(self):
        self.thread.start()
        return self

    def close(self):
        try:
            self.worker.close()
        finally:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join(2)


class WorkerClient:
    def __init__(self, host, port, token, timeout=8):
        if not host or any(c in host for c in "/\\\r\n"):
            raise ValueError("请输入有效的发射电脑IP或主机名")
        self.host, self.port, self.token, self.timeout = host, int(port), token, timeout

    def call(self, path, payload=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
            connection.request("GET" if body is None else "POST", path, body,
                {"Authorization": "Bearer "+self.token, "Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read(65537)
            if len(data) > 65536:
                raise RuntimeError("工作端响应过大")
            value = json.loads(data)
            if response.status != 200:
                raise RuntimeError(value.get("error", f"工作端HTTP {response.status}"))
            return value
        finally:
            connection.close()
