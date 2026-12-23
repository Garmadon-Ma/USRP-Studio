from __future__ import annotations

import json
import secrets
import shutil
from pathlib import Path
import threading
import time

import numpy as np

from . import PROTOCOL_VERSION, __version__
from .dsp import StreamingDecimator
from .labview_compat import DEFAULT_PN_SEED
from .plan import Plan, PlanQueue, digest
from .radio import SimulationRadio, create_radio
from .storage import AttemptStore, atomic_json, find_completed, utc_now


class Coordinator:
    def __init__(self, plan, client, settings, on_event=lambda event: None, factory=create_radio):
        self.plan, self.client, self.settings = plan.validate(), client, settings
        self.on_event, self.factory = on_event, factory
        self.cancel, self.gate = threading.Event(), threading.Event()
        self.pause_requested = False
        self.thread = None
        self.state = "idle"
        self.results = []

    def emit(self, kind, **values):
        self.on_event({"kind": kind, **values})

    def phase(self, state, message, **values):
        self.state = state
        self.emit("state", state=state, message=message, **values)

    def start(self):
        if self.thread and self.thread.is_alive():
            raise RuntimeError("计划正在执行")
        self.thread = threading.Thread(target=self.run, daemon=True, name="acquisition-plan")
        self.thread.start()

    def stop(self):
        self.cancel.set()
        self.gate.set()

    def pause(self):
        self.pause_requested = True

    def resume(self):
        self.gate.set()

    def wait_gate(self, state, message, **values):
        self.gate.clear()
        self.phase(state, message, **values)
        if (state == 'distance' and self.settings.get("auto_confirm_simulation")
                and self.settings["backend"] == "simulation"):
            return
        while not self.gate.wait(.1):
            if self.cancel.is_set():
                raise InterruptedError("计划已停止")
        if self.cancel.is_set():
            raise InterruptedError("计划已停止")

    def run(self):
        tasks = self.plan.tasks()
        task = None
        try:
            self.phase("connecting", "正在核对发射工作端")
            health = self.client.call("/health")
            if health.get("backend") != self.settings["backend"] or health.get("role") != "tx" or health.get("protocol") != PROTOCOL_VERSION:
                raise RuntimeError("两端运行模式或协议不一致，请核对软件版本和设备模式")
            context = {"backend": self.settings["backend"], "tx_device": health["device"],
                       "tx_antenna": health["antenna"], "rx_device": self.settings["rx_device"],
                       "rx_antenna": self.settings["rx_antenna"],
                       "save_hardware": self.settings.get("save_hardware", False),
                       "application_version": __version__, "dsp_version": 3}
            root = Path(self.settings["output_dir"]).resolve() / ("SIMULATION" if context["backend"] == "simulation" else "HARDWARE") / digest(self.plan.to_dict())[:16] / digest(context)[:12]
            root.mkdir(parents=True, exist_ok=True)
            atomic_json(root/"plan.json", {"plan": self.plan.to_dict(), "context": context,
                                           "tasks": tasks})
            self.emit("output", path=str(root))
            confirmed_distance = None
            self.distance_confirmations = []
            for index, task in enumerate(tasks):
                if self.cancel.is_set():
                    raise InterruptedError("计划已停止")
                if self.pause_requested:
                    self.pause_requested = False
                    self.wait_gate("paused", "已在任务边界暂停，点击继续执行")
                self.emit("task", task=task, index=index, total=len(tasks))
                self.phase("verifying", "核对已有采集回执")
                existing = find_completed(root, task, context)
                if existing:
                    self.emit("completed", task=task, index=index, total=len(tasks),
                              folder=str(existing[0].parent), skipped=True,
                              metadata=existing[1]["metadata"])
                    continue
                if confirmed_distance != task["distance"]:
                    self.wait_gate("distance", f"请将收发距离调整为 {task['distance']:g} 米，确认后继续",
                                   distance=task["distance"])
                    confirmed_distance = task["distance"]
                    self.distance_confirmations.append({'distance_m':confirmed_distance,
                        'confirmed_utc':utc_now(), 'simulated_confirmation':bool(self.settings.get('auto_confirm_simulation') and context['backend']=='simulation')})
                    atomic_json(root/'distance_confirmations.json',self.distance_confirmations)
                self._one(task, root, context, index, len(tasks))
            self.phase("completed", "全部采集任务已完成", total=len(tasks))
        except InterruptedError as exc:
            self.phase("stopped", str(exc), task=task)
        except Exception as exc:
            self.phase("failed", str(exc), task=task)
        finally:
            self.emit("finished", state=self.state)

    def _one(self, task, root, context, index, total):
        store = AttemptStore(root, task, context)
        identity = {"attempt_id": store.attempt_id, "task_hash": task["task_hash"]}
        seed = int(digest(identity)[:8], 16) % ((1 << task["pn_order"])-1) + 1
        heartbeat_done = threading.Event()
        heartbeat_errors = []
        control_lock = threading.Lock()
        transmitting_required = False
        rx = None
        prepared = False

        def heartbeat():
            while not heartbeat_done.wait(.8):
                try:
                    with control_lock:
                        if heartbeat_done.is_set():
                            return
                        value = self.client.call("/heartbeat", identity)
                        allowed={'transmitting'} if transmitting_required else {'prepared','starting','transmitting'}
                        self._validate_ack(value,identity,allowed)
                except Exception as exc:
                    heartbeat_errors.append(str(exc))
                    return

        def check():
            if self.cancel.is_set():
                raise InterruptedError("采集已停止")
            if heartbeat_errors:
                raise RuntimeError("发射端连接或运行失败："+heartbeat_errors[0])

        pulse = None
        try:
            self.phase("configuring", "正在配置收发参数")
            prepared = True  # A timed-out mutation may have succeeded remotely.
            tx_info = self.client.call("/prepare", {**identity, "task": task, "seed": seed})
            self._validate_ack(tx_info,identity,{'prepared'})
            pulse = threading.Thread(target=heartbeat, daemon=True, name="control-heartbeat")
            pulse.start()
            rx = self.factory(self.settings["backend"], "rx", device=self.settings["rx_device"],
                              dll_path=self.settings.get("dll_path"), seed=seed,
                              speed=self.settings.get("simulation_speed", 1.0))
            rx_info = rx.configure(task, self.settings["rx_antenna"])
            rx.rate = rx_info["actual_rate"]
            if abs(tx_info["readback"]["actual_rate"]-rx_info["actual_rate"]) > 1e-6:
                raise RuntimeError("收发实际采样率不一致")
            check()
            self.phase("starting", "启动发射并等待持续运行确认")
            with control_lock:
                started = self.client.call("/start", identity)
                self._validate_ack(started,identity,{'transmitting'})
                transmitting_required = True
            self.phase("settling", "等待发射与接收链路稳定")
            deadline = time.monotonic()+task.get("settle_seconds", self.settings.get("settle_seconds", 1.0))
            while time.monotonic() < deadline:
                check()
                self.cancel.wait(min(.05, max(0, deadline-time.monotonic())))
            check()
            self.phase("capturing", "正在保存连续 I/Q 数据")
            metadata = self._capture(task, rx, store, check)
            rx.close()
            rx = None
            with control_lock:
                # Short captures may finish before the first periodic heartbeat.
                # Confirm the transmitter did not stop early before our own stop.
                status = self.client.call('/status')
                self._validate_ack(status,identity,{'transmitting'})
                transmitting_required = False
                stopped = self.client.call("/stop", identity)
                self._validate_ack(stopped,identity,{'stopped'},require_stop=True)
                heartbeat_done.set()
            prepared = False
            check()
            self.phase("saving", "写入校验信息与完成回执")
            metadata.update({"tx": tx_info["readback"], "rx": rx_info,
                "pn_initial_state_seed": DEFAULT_PN_SEED,
                "filter_span_definition": "RRC total span in symbols",
                "continuity": "checked_driver_status_and_timestamps" if context["backend"] == "ni" else "simulated",
                "normalized": False, "storage_dtype": "complex64",
                "distance_confirmation": self.distance_confirmations[-1],
                "simulated": context["backend"] == "simulation"})
            store.finish(metadata)
            self.results.append(store.folder)
            self.emit("completed", task=task, index=index, total=total, folder=str(store.folder),
                      skipped=False, metadata=metadata)
        except Exception as exc:
            store.fail(exc)
            raise
        finally:
            heartbeat_done.set()
            if prepared:
                try:
                    with control_lock:
                        self.client.call("/stop", identity)
                except Exception as exc:
                    self.emit("log", message="停止指令未确认，请检查工作端状态；失联任务由本地看门狗处理："+str(exc))
            if pulse:
                pulse.join(1)
            if rx:
                rx.close()

    @staticmethod
    def _validate_ack(value,identity,states,require_stop=False):
        if (not isinstance(value,dict)
                or any(value.get(key)!=expected for key,expected in identity.items())):
            raise RuntimeError('发射端任务/尝试确认不匹配')
        if value.get('state') not in states:
            raise RuntimeError('发射端状态异常：'+str(value.get('error') or value.get('state')))
        if require_stop and value.get('stop_confirmed') is not True:
            raise RuntimeError('发射端设备关闭尚未确认')

    def _capture(self, task, rx, store, check):
        factor = task["hardware_rate"]//task["rate"]
        decimator = StreamingDecimator(factor)
        target = round(task["duration"]*task["rate"])
        warmup = decimator.warmup
        hardware_target = target*factor + warmup
        base_name = "original_iq" if factor == 1 else f"baseband_{task['rate']//1000}k" if task['rate']%1000==0 else f"baseband_{task['rate']}"
        store.allocate(base_name, target)
        save_raw = self.settings.get("save_hardware", False) and factor > 1
        if save_raw:
            raw_name=f"hardware_{task['hardware_rate']//1000}k_with_prefix" if task['hardware_rate']%1000==0 else f"hardware_{task['hardware_rate']}_with_prefix"
            store.allocate(raw_name, hardware_target)
        rx.start_rx(hardware_target)
        raw_count = base_count = 0
        discard = warmup//factor
        first_timestamp = None
        power_sum = 0.0
        peak = 0.0
        clipped = 0
        last_preview = 0.0
        preview_buffer = np.empty(0,dtype=complex)
        deadline = time.monotonic()+task["duration"]*max(1, 1/self.settings.get("simulation_speed", 1))+30
        while raw_count < hardware_target:
            check()
            if time.monotonic() > deadline:
                raise TimeoutError("接收超过任务时限")
            block, stamp = rx.receive(min(32768, hardware_target-raw_count), self.cancel)
            if not len(block) or not np.isfinite(block).all():
                raise ValueError("接收数据为空或包含非有限值")
            if first_timestamp is None:
                first_timestamp = stamp
            if save_raw:
                store.append(raw_name, block)
            raw_count += len(block)
            clipped += int(np.count_nonzero((abs(block.real) >= .98) | (abs(block.imag) >= .98)))
            peak = max(peak, float(np.max(np.maximum(abs(block.real), abs(block.imag)))))
            converted = decimator.process(block)
            if discard:
                cut = min(discard, len(converted))
                converted = converted[cut:]
                discard -= cut
            converted = converted[:target-base_count]
            if len(converted):
                preview_buffer = np.concatenate((preview_buffer,converted))[-32768:]
                store.append(base_name, converted)
                base_count += len(converted)
                power_sum += float(np.sum(abs(converted)**2))
            now = time.monotonic()
            if now-last_preview > .15 or raw_count == hardware_target:
                self.emit("progress", fraction=base_count/target, samples=base_count, target=target,
                          task_id=task["task_id"])
                if len(converted):
                    self.emit("preview", data=preview_buffer.copy(), rate=task["rate"], task=task,
                              source="仿真采集" if self.settings["backend"] == "simulation" else "实时接收")
                last_preview = now
        check()
        if base_count != target:
            raise ValueError(f"基带采集点数不完整：{base_count}/{target}")
        power = power_sum/base_count
        if power <= 1e-14:
            raise ValueError("接收平均功率接近零，请检查发射和连接")
        if clipped:
            raise ValueError(f"检测到{clipped}个接近满量程的硬件点，请降低增益后重新采集")
        return {"baseband_samples": base_count, "hardware_samples_including_prefix": raw_count,
                "baseband_rate_sps": task["rate"], "hardware_rate_sps": task["hardware_rate"],
                "duration_s": task["duration"], "mean_power": power,
                "mean_power_dbfs": float(10*np.log10(power)), "peak_component": peak,
                "clipped_hardware_samples": clipped, "hardware_prefix_samples": warmup,
                "fir_group_delay_hardware_samples": decimator.delay,
                "first_hardware_timestamp": first_timestamp,
                "first_baseband_timestamp": first_timestamp+(warmup-decimator.delay)/task["hardware_rate"],
                "baseband_filename": base_name+".npy"}


class QuickSimulation(Coordinator):
    """Run every queued task locally, with no RF or reuse of previous recordings."""

    def __init__(self, output_dir, on_event, *, plan: Plan | PlanQueue, default_settle=0):
        super().__init__(plan, None, {"backend": "simulation"},
                         lambda event: on_event(dict(event, quick_simulation=True)))
        self.output_dir = Path(output_dir)
        self.tasks = plan.tasks()
        self.default_settle = default_settle

    def _check_stop(self):
        if self.cancel.is_set():
            raise InterruptedError("模拟采集已停止")

    def run(self):
        try:
            for index, task in enumerate(self.tasks):
                self._check_stop()
                self.emit("task", task=task, index=index)
                self._record(task)
        except Exception as exc:
            self.state = "stopped" if isinstance(exc, InterruptedError) else "failed"
            self.emit("finished", state=self.state, message=str(exc))
        else:
            self.state = "completed"
            self.emit("finished", state=self.state)

    def _record(self, task):
        seed = secrets.randbits(32)
        context = {"backend": "simulation", "application_version": __version__,
                   "mode": "quick_simulation", "noise_seed": seed,
                   "save_hardware": False}
        store = None
        self.state = "capturing"
        try:
            self._check_stop()
            # Never use the configured NI devices, network client or plan resume cache.
            rx = SimulationRadio("rx", seed=seed)
            try:
                info = rx.configure(task, "SIMULATED")
                root = self.output_dir.resolve() / "SIMULATION" / task["modulation"]
                root.mkdir(parents=True, exist_ok=True)
                samples = round(task["rate"] * task["duration"])
                required = samples * np.dtype(np.complex64).itemsize
                if shutil.disk_usage(root).free < required:
                    raise OSError(f"保存目录空间不足，采样数据需要 {required / 1e9:.3f} GB")
                self.cancel.wait(task.get("settle_seconds", self.default_settle))
                self._check_stop()
                store = AttemptStore(root, task, context)
                metadata = self._capture(task, rx, store, self._check_stop)
            finally:
                rx.close()
            self._check_stop()
            metadata.update(simulated=True, rx=info, pn_initial_state_seed=DEFAULT_PN_SEED,
                            filter_span_definition="RRC total span in symbols",
                            continuity="simulated", normalized=False, storage_dtype="complex64")
            store.finish(metadata)
        except Exception as exc:
            if store is not None:
                try:
                    store.fail(exc)
                except OSError as error:
                    raise RuntimeError(f"{exc} · 回执写入失败 {error}") from exc
            raise
        self.emit("completed", task=task, folder=str(store.folder), metadata=metadata)
