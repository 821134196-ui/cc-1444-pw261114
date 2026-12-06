"""核心值对象：段、任务、观察反馈。

任务由多段输入组成。段之间是异构的：部分段体积大、重新拉取代价远高于其他段，
调度器必须把这种差异计入指派决策，而不是只数「命中了几段」。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Presence(str, Enum):
    """目录中一个 (节点, 段) 条目的软状态。

    PRESENT: 最近一次心跳仍确认该段存在，且未超过 TTL。
    STALE:   心跳曾报告过该段，但记录已超过 TTL——容器可能已在确认之前重启，
             报告不能直接当命中，只能按历史观察得到的命中概率定价。
    MISSING: 心跳明确显示节点上已无此段（被驱逐），或启动端观察确认缺失。
    """

    PRESENT = "PRESENT"
    STALE = "STALE"
    MISSING = "MISSING"


class ObservationKind(str, Enum):
    """启动端（实际执行容器）回传给目录的观察类型。"""

    HIT = "HIT"                      # 启动时段确实还在，目录声明有效
    MISSING_EVICTED = "MISSING_EVICTED"      # 段已被驱逐（目录称 PRESENT/STALE，实际不在）
    MISSING_RESTART = "MISSING_RESTART"      # 容器重启导致本地缓存全部丢失
    CONFIRMED_MISSING = "CONFIRMED_MISSING"  # 启动时确认目录的 MISSING 判断正确


@dataclass(frozen=True)
class Segment:
    """一个不可变的数据段。

    size_mb:          段体积（MB）。
    pull_seconds:     冷节点上拉取该段需要的秒数——异构段的「贵」就体现在这里。
    retention_per_s:  在节点缓存中每保留一秒的成本（占盘/内存/管理开销）。
    """

    seg_id: str
    size_mb: float
    pull_seconds: float
    retention_per_s: float = 0.0

    @property
    def pull_cost(self) -> float:
        """重新拉取代价（秒口径），即该段「有多贵」。"""
        return self.pull_seconds


@dataclass(frozen=True)
class Task:
    """一个多段输入的作业。"""

    task_id: str
    segment_ids: tuple[str, ...]
    compute_seconds: float
    arrival: float = 0.0

    def __post_init__(self) -> None:
        if not self.segment_ids:
            raise ValueError(f"任务 {self.task_id} 至少需要一个输入段")
        if len(set(self.segment_ids)) != len(self.segment_ids):
            raise ValueError(f"任务 {self.task_id} 的输入段存在重复")


@dataclass(frozen=True)
class Observation:
    """启动端在实际启动容器时对单个 (节点, 段) 的观察反馈。

    目录里的 PRESENT 只是心跳层面的声明；真正打开本地缓存时，段可能已经消失。
    该观察沿反馈通道回传目录，用于把软状态修正为事实，并更新 STALE 命中概率。
    """

    node_id: str
    seg_id: str
    kind: ObservationKind
    at: float
    expected: Presence  # 目录此前给出的状态，便于审计反馈是否推翻了声明

    @property
    def is_hit(self) -> bool:
        return self.kind is ObservationKind.HIT

    @property
    def is_miss(self) -> bool:
        return self.kind in (
            ObservationKind.MISSING_EVICTED,
            ObservationKind.MISSING_RESTART,
        )
