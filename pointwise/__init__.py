"""pointwise: 节点缓存目录与任务指派服务（离散事件仿真）。

模块划分：
- models:    段、任务、观察反馈等核心值对象
- directory: 缓存目录（TTL 软状态 + 观察反馈闭环）
- node:      节点运行时（LRU 缓存、队列、保留成本）
- scheduler: 指派策略（纯邻近性 / 带等待预估）
- runtime:   离散事件仿真内核与启动端反馈回路
- metrics:   运行指标汇总与策略对照
- scenarios: 空闲冷节点 + 忙碌热节点验证场景
"""

from .models import Observation, ObservationKind, Presence, Segment, Task
from .directory import CacheDirectory, EntryView
from .node import NodeRuntime
from .scheduler import ProximityPolicy, WaitAwarePolicy
from .runtime import Simulation, TaskRecord
from .metrics import RunMetrics, compare_runs
from .scenarios import build_scenario, Scenario

__all__ = [
    "Observation",
    "ObservationKind",
    "Presence",
    "Segment",
    "Task",
    "CacheDirectory",
    "EntryView",
    "NodeRuntime",
    "ProximityPolicy",
    "WaitAwarePolicy",
    "Simulation",
    "TaskRecord",
    "RunMetrics",
    "compare_runs",
    "build_scenario",
    "Scenario",
]
