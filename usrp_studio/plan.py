from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import product
import json
import math

FORMATS = {"BPSK": 2, "QPSK": 4, "8PSK": 8, "16PSK": 16,
           "32PSK": 32, "64PSK": 64, "16QAM": 16, "64QAM": 64, "256QAM": 256}


def hardware_rate(rate):
    """Exact N210/2930 clock divisors; low rates use the existing 10x converter."""
    if type(rate) is not int or not 1 <= rate <= 25000000:
        raise ValueError('采样率须为正整数，且不超过25 MS/s')
    for factor in (1,10):
        value=rate*factor
        divisor=round(100000000/value)
        if (4<=divisor<=512 and divisor*value==100000000
                and (divisor<=128 or divisor%2==0)
                and (divisor<=256 or divisor%4==0)):
            return value
    raise ValueError('该采样率不受当前设备配置支持，请输入可用值，如20k、100k、250k、400k、500k或1M。')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass
class Plan:
    name: str = "PSK / QAM 标准采集计划"
    rates: list[int] = field(default_factory=lambda: [20000, 400000, 1000000])
    modulations: list[str] = field(default_factory=lambda: ["8PSK", "16PSK", "BPSK", "QPSK", "16QAM", "64QAM"])
    distances: list[float] = field(default_factory=lambda: [1, 5])
    repetitions: int = 10
    duration: float = 20.0
    carrier: float = 900e6
    sps: int = 16
    alpha: float = 0.5
    filter_span: int = 4
    pn_order: int = 13
    tx_peak: float = 0.65
    gains: dict = field(default_factory=lambda: {"1": {"tx": 0.0, "rx": 0.0},
                                               "5": {"tx": 0.0, "rx": 0.0}})
    settle_seconds: float | None = None
    # Sparse counts for conditions shortened by removing individual queue rows.
    repeat_overrides: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def condition_key(distance, rate, modulation):
        return f"{distance:g}/{rate}/{modulation}"

    def repeat_count(self, distance, rate, modulation):
        key = self.condition_key(distance, rate, modulation)
        return self.repeat_overrides.get(key, self.repetitions)

    def conditions(self):
        for distance, rate, modulation in product(self.distances, self.rates, self.modulations):
            key = self.condition_key(distance, rate, modulation)
            yield distance, rate, modulation, key, self.repeat_overrides.get(key, self.repetitions)

    def task_count(self):
        return sum(count for *_, count in self.conditions())

    def without_row(self, index):
        """Remove a single repeat, retaining the other conditions in the same editable group."""
        for _, _, _, key, count in self.conditions():
            if 0 <= index < count:
                break
            index -= count
        else:
            raise IndexError("任务行不存在")
        updated = replace(self, repeat_overrides={**self.repeat_overrides, key: count-1})
        remaining = [(d,r,m,n) for d,r,m,_,n in updated.conditions() if n]
        if not remaining:
            return None
        # Drop an editor option only when no remaining task uses it.
        distances = list(dict.fromkeys(d for d,_,_,_ in remaining))
        rates = {r for _,r,_,_ in remaining}
        mods = {m for _,_,m,_ in remaining}
        updated.distances = distances
        updated.rates = [r for r in self.rates if r in rates]
        updated.modulations = [m for m in self.modulations if m in mods]
        updated.gains = {f"{d:g}": self.gains[f"{d:g}"] for d in distances}
        updated.repetitions = max(n for _,_,_,n in remaining)
        updated.repeat_overrides = {k:n for *_,k,n in updated.conditions() if n != updated.repetitions}
        return updated.validate()

    def retain_overrides(self, original):
        """Keep deletions across form edits, including changes to gain or duration."""
        if not original.repeat_overrides:
            return self
        keys = {key for *_,key,_ in self.conditions()}
        # Explicitly editing the repeat count applies it to all surviving conditions.
        counts = {k:n for k,n in original.repeat_overrides.items()
                  if k in keys and (not n or self.repetitions == original.repetitions)}
        return replace(self, repeat_overrides=counts).validate()

    def validate(self):
        if self.settle_seconds is not None and not (0 <= self.settle_seconds <= 60):
            raise ValueError("稳定等待须在0到60秒之间")
        for name, values in (("采样率", self.rates), ("调制", self.modulations), ("距离", self.distances)):
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name}不能为空或重复")
        for rate in self.rates:hardware_rate(rate)
        if any(m not in FORMATS for m in self.modulations):
            raise ValueError("包含不支持的调制类型")
        if type(self.repetitions) is not int or not 1 <= self.repetitions <= 10000:
            raise ValueError("重复次数必须为1到10000的整数")
        for name in ("duration", "carrier", "alpha", "tx_peak"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name}必须为有限数值")
        if not 0 < self.duration <= 3600 or not 50e6 <= self.carrier <= 2.2e9:
            raise ValueError("时长必须在0到3600秒之间，2930载频须在50MHz到2.2GHz之间")
        if type(self.sps) is not int or not 2 <= self.sps <= 128:
            raise ValueError("每符号点数必须为2到128的整数")
        if not 0 < self.alpha <= 1 or not 0 < self.tx_peak <= 0.9:
            raise ValueError("滚降系数必须在0到1之间，发射峰值必须大于0且不超过0.9")
        if type(self.filter_span) is not int or not 2 <= self.filter_span <= 32 or self.filter_span % 2:
            raise ValueError("RRC跨度须为2到32之间的偶数个符号")
        if type(self.pn_order) is not int or not 13 <= self.pn_order <= 20:
            raise ValueError("PN阶数须为13到20的整数")
        for rate in self.rates:
            if not math.isclose(self.duration * rate, round(self.duration * rate), abs_tol=1e-7):
                raise ValueError("采集时长乘以基带速率必须是整数点")
        for distance in self.distances:
            if not math.isfinite(distance) or not 0 < distance <= 10000:
                raise ValueError("距离必须为正数")
            gain = self.gains.get(f"{distance:g}")
            if not gain or any(gain.get(r) is None or not math.isfinite(gain[r])
                               or not 0 <= gain[r] <= 30 for r in ("tx", "rx")):
                raise ValueError(f"请为{distance:g}米配置0到30dB的收发增益")
        if len(self.rates) * len(self.modulations) * len(self.distances) * self.repetitions > 100000:
            raise ValueError("单个计划最多100000项")
        if not isinstance(self.repeat_overrides, dict):
            raise ValueError("任务重复次数格式错误")
        if self.repeat_overrides:
            keys = {key for *_,key,_ in self.conditions()}
            if any(k not in keys or type(n) is not int or not 0 <= n < self.repetitions
                   for k,n in self.repeat_overrides.items()):
                raise ValueError("任务条件或重复次数无效")
            if not self.task_count():
                raise ValueError("所选条件下没有剩余任务")
        return self

    def to_dict(self):
        data = asdict(self)
        if not self.repeat_overrides:
            del data["repeat_overrides"]
        if self.settle_seconds is None:
            del data["settle_seconds"]
        return data

    @classmethod
    def from_dict(cls, value):
        if "configuration" in value:
            value = value["configuration"]
        if "groups" in value:
            groups = value["groups"]
            if not isinstance(groups, list) or not groups or any(
                    not isinstance(g, dict) or "groups" in g or "configuration" in g for g in groups):
                raise ValueError("任务组格式错误")
            return PlanQueue([cls.from_dict(g) for g in groups])
        if "iq_rates_sps" in value:
            # Read the original example plan without inventing calibrated gains.
            gains = {k: {"tx": g.get("tx_gain_db"), "rx": g.get("rx_gain_db")}
                     for k, g in value.get("gain_calibration_by_distance", {}).items()}
            return cls(rates=value["iq_rates_sps"], modulations=value["modulations"],
                       distances=value["distances_m"], repetitions=value["repetitions_per_condition"],
                       duration=value["capture_duration_s"], carrier=value["carrier_hz"],
                       sps=value["samples_per_symbol"], alpha=value["filter"]["alpha"],
                       filter_span=value["filter"]["length"], pn_order=value["pn_sequence_order"], gains=gains)
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in value.items() if k in allowed})

    def tasks(self):
        self.validate()
        return list(self._rows(digest(self.to_dict()), 0))

    def _rows(self, plan_hash, offset):
        for distance, rate, modulation, _, count in self.conditions():
            for rep in range(1, count+1):
                offset += 1
                row = {"task_id": f"task_{offset:04d}", "plan_hash": plan_hash,
                       "distance": distance, "rate": rate, "hardware_rate": hardware_rate(rate),
                       "modulation": modulation, "repetition": rep, "duration": self.duration,
                       "carrier": self.carrier, "sps": self.sps, "alpha": self.alpha,
                       "filter_span": self.filter_span, "pn_order": self.pn_order,
                       "tx_peak": self.tx_peak, "gains": self.gains[f"{distance:g}"]}
                if self.settle_seconds is not None:
                    row["settle_seconds"] = self.settle_seconds
                row["task_hash"] = digest(row)
                yield row


@dataclass
class PlanQueue:
    """Ordered capture groups. Each group expands only its own conditions."""
    groups: list[Plan]

    def validate(self):
        if not self.groups:
            raise ValueError("请先添加任务")
        count = 0
        for group in self.groups:
            group.validate()
            count += group.task_count()
            if count > 100000:
                raise ValueError("任务队列最多100000项")
        return self

    def combined_editor(self):
        """A shared editor is safe only if it reproduces the exact ordered conditions."""
        first = self.groups[0]
        if len(self.groups) == 1:
            return first
        mods = []
        for group in self.groups:
            if group.repeat_overrides or replace(group, name=first.name, modulations=first.modulations) != first:
                return None
            for mod in group.modulations:
                if mod in mods:
                    return None
                mods.append(mod)
        combined = replace(first, modulations=mods)
        if list(combined.conditions()) != [c for group in self.groups for c in group.conditions()]:
            return None
        return combined

    def to_dict(self):
        return {"groups": [g.to_dict() for g in self.groups]}

    def tasks(self):
        self.validate()
        plan_hash = digest(self.to_dict())
        result = []
        for group in self.groups:
            result.extend(group._rows(plan_hash, len(result)))
        return result


def validate_task(task):
    if digest({k: v for k, v in task.items() if k != "task_hash"}) != task.get("task_hash"):
        raise ValueError("任务摘要不匹配")
    plan = Plan(rates=[task["rate"]], modulations=[task["modulation"]],
                distances=[task["distance"]], repetitions=1, duration=task["duration"],
                carrier=task["carrier"], sps=task["sps"], alpha=task["alpha"],
                filter_span=task["filter_span"], pn_order=task["pn_order"],
                tx_peak=task["tx_peak"], settle_seconds=task.get("settle_seconds"), gains={f"{task['distance']:g}": task["gains"]})
    plan.validate()
    if task["hardware_rate"] != hardware_rate(task["rate"]):
        raise ValueError("目标速率与硬件速率映射不匹配")


def short_demo():
    return Plan(name="本机仿真联调 · 18项", distances=[1], repetitions=1, duration=0.5)
