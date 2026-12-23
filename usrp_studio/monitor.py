"""Receive-only live view: one owner thread, bounded memory, no capture files."""
from __future__ import annotations

import threading
import time
import uuid

import numpy as np

from .dsp import StreamingDecimator
from .radio import create_radio


class LiveMonitor:
    def __init__(self, task, settings, on_event, factory=create_radio):
        self.task, self.settings, self.on_event, self.factory = task, settings, on_event, factory
        self.identity = uuid.uuid4().hex
        self.cancel = threading.Event()
        self.thread = None
        self.radio = None
        self.closed = True
        self.frames = 0
        self.state = 'idle'

    def emit(self, kind, **values):
        self.on_event({'kind': kind, 'monitor_id': self.identity, **values})

    def start(self):
        if self.thread is not None:
            raise RuntimeError('监听实例不能重复启动')
        self.state = 'starting'
        self.thread = threading.Thread(target=self.run, daemon=True, name='live-rx-monitor')
        self.thread.start()

    def stop(self):
        self.cancel.set()

    def close(self, timeout=3):
        self.stop()
        if self.thread:
            self.thread.join(timeout)
        if (self.thread and self.thread.is_alive()) or not self.closed:
            raise RuntimeError('接收监听尚未关闭，暂不能启动其他设备操作')

    def run(self):
        error = None
        try:
            self.radio = self.factory(self.settings['backend'], 'rx', device=self.settings['rx_device'],
                dll_path=self.settings.get('dll_path') or None, seed=123,
                speed=self.settings.get('simulation_speed', 1))
            self.closed = False
            readback = self.radio.configure(self.task, self.settings['rx_antenna'])
            self.radio.rate = readback['actual_rate']
            self.radio.start_rx(None)
            self.state = 'listening'
            self.emit('monitor_status', state='listening', readback=readback)
            converter = StreamingDecimator(self.task['hardware_rate']//self.task['rate'])
            discard = converter.warmup//converter.factor
            pending = np.empty(0, dtype=complex)
            last_frame = 0
            while not self.cancel.is_set():
                block, stamp = self.radio.receive(32768, self.cancel)
                if not len(block) or not np.isfinite(block).all():
                    raise ValueError('监听接收数据为空或含无效数值')
                converted = converter.process(block)
                if discard:
                    cut = min(discard, len(converted))
                    converted, discard = converted[cut:], discard-cut
                pending = np.concatenate((pending, converted))[-32768:]
                now = time.monotonic()
                if len(pending)>=8 and now-last_frame>=.15 and not self.cancel.is_set():
                    self.frames += 1
                    self.emit('preview', data=pending.copy(), rate=self.task['rate'], task=self.task,
                        timestamp=stamp, source='仿真监听' if self.settings['backend']=='simulation' else '实时监听')
                    last_frame = now
        except InterruptedError as exc:
            if not self.cancel.is_set():
                error = str(exc)
        except Exception as exc:
            error = str(exc)
        finally:
            if self.radio:
                try:
                    self.radio.close()
                except Exception as exc:
                    error = '接收设备关闭失败：'+str(exc)
                self.closed = bool(self.radio.closed)
            self.state = 'failed' if error else 'stopped'
            self.emit('monitor_status', state=self.state, error=error, close_confirmed=self.closed, frames=self.frames)
