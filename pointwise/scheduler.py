"""任务指派策略。

两种策略共用同一份段级成本模型，区别只在决策时计入哪些代价：

ProximityPolicy（纯邻近性基线）
    只按「预计少拉多少数据」给节点打分，完全忽略节点排队长度和预计等待。
    热点节点缓存全、邻近性高，于是所有作业都堆过去，队列无限增长——
    这正是只看数据局部性、不看等待的调度器的典型失败模式。

WaitAwarePolicy（带等待预估）
    打分 = 预计完成时间 + 保留代价项，其中
      预计完成时间 = 排队等待到节点空闲 + 缺失段串行拉取 + 计算；
      缺失段拉取按目录软状态的期望定价（PRESENT 命中 / STALE 按后验概率 /
      MISSING 全价）；
      保留代价 = 规划期内该节点缓存中所有段的保留费率 × 规划时长。
    另设防饿死硬上限：任务等待超过阈值后，邻近性权重退化为零，纯按完成时间指派，
    从机制上保证作业不会被无限推迟。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from .directory import CacheDirectory, EntryView
from .models import Presence, Segment, Task


@dataclass(frozen=True)
class NodeView:
    """调度时刻节点的投影视图（不暴露节点内部可变状态）。"""

    node_id: str
    busy: bool
    projected_free_at: float
    queue_depth: int
    capacity_mb: float
    used_mb: float
    held_retention_rate: float = 0.0
    pull_bandwidth: float = 1.0


@dataclass(frozen=True)
class Assignment:
    task_id: str
    node_id: str
    score: float
    estimated_wait: float
    estimated_pull: float
    estimated_present_savings: float  # 预计命中所节省的拉取秒数
    expected_completion: float
    chosen_view: EntryView  # 保留决策依据，便于审计/测试


class SchedulingPolicy(ABC):
    name = "policy"

    max_queue_depth: int = 32  # 类级默认；数据类子类把它声明为可覆盖字段

    @abstractmethod
    def score(
        self,
        task: Task,
        view: NodeView,
        entries: list[EntryView],
        segments: dict[str, Segment],
        now: float,
    ) -> tuple[float, dict[str, float]]:
        """返回 (分数, 分解项)。分数越小越优。"""

    def schedule(
        self,
        task: Task,
        views: list[NodeView],
        directory: CacheDirectory,
        segments: dict[str, Segment],
        now: float,
    ) -> Optional[Assignment]:
        """在可行节点中选择指派；全部超载时返回 None（任务延后重试）。"""
        entries_by_node = {
            v.node_id: directory.view_for(v.node_id, task.segment_ids, now)
            for v in views
        }
        best: Optional[Assignment] = None
        for view in views:
            if view.queue_depth >= self.max_queue_depth:
                continue
            entries = entries_by_node[view.node_id]
            score, parts = self.score(task, view, entries, segments, now)
            if math.isnan(score):
                continue
            if best is None or score < best.score:
                wait = max(0.0, view.projected_free_at - now)
                best = Assignment(
                    task_id=task.task_id,
                    node_id=view.node_id,
                    score=score,
                    estimated_wait=wait,
                    estimated_pull=parts["pull"],
                    estimated_present_savings=parts["savings"],
                    expected_completion=now + wait + parts["pull"] + task.compute_seconds,
                    chosen_view=entries[0],
                )
        return best


def expected_pull_seconds(
    entries: list[EntryView],
    segments: dict[str, Segment],
    pull_bandwidth: float,
) -> tuple[float, float, float]:
    """按目录软状态计算一个任务在某节点上的期望拉取代价。

    返回 (期望拉取秒数, 命中节省的秒数, 名义全价拉取秒数)。
    - PRESENT: 视为命中，拉取 0；
    - STALE:   段可能已消失，期望拉取 = (1 - 后验命中概率) × 标称拉取秒数；
    - MISSING/未知: 全价拉取。
    """
    expected = 0.0
    savings = 0.0
    nominal = 0.0
    for e in entries:
        full = segments[e.seg_id].pull_seconds / pull_bandwidth
        nominal += full
        if e.presence is Presence.PRESENT:
            savings += full
        elif e.presence is Presence.STALE:
            p_hit = e.stale_hit_prob
            expected += (1.0 - p_hit) * full
            savings += p_hit * full
        else:
            expected += full
    return expected, savings, nominal


@dataclass
class ProximityPolicy(SchedulingPolicy):
    """纯邻近性：只最大化命中节省的拉取量，不看等待。

    分数为负的预计节省（越小越优 → 节省越大越优），同节省按节点 id 稳定破平。
    等待、保留代价完全不进入决策，因此热点节点会持续吸走全部作业。
    """

    name: str = "proximity"
    tie_order: tuple[str, ...] = ()
    max_queue_depth: int = 32

    def score(
        self,
        task: Task,
        view: NodeView,
        entries: list[EntryView],
        segments: dict[str, Segment],
        now: float,
    ) -> tuple[float, dict[str, float]]:
        _expected_pull, savings, _nominal = expected_pull_seconds(
            entries, segments, view.pull_bandwidth
        )
        # 同邻近性时用稳定的节点序破平（权重 1e-9，不改变邻近性主导的性质）
        try:
            tie = self.tie_order.index(view.node_id) * 1e-9
        except ValueError:
            tie = len(self.tie_order) * 1e-9
        return -savings + tie, {"pull": _expected_pull, "savings": savings}


@dataclass
class WaitAwarePolicy(SchedulingPolicy):
    """带等待预估的完成时间策略，含保留代价与防饿死机制。

    retention_weight: 保留成本折算进分数的权重（保留费率单位与秒口径对齐）。
    planning_horizon: 保留代价的规划期（秒），默认取一次「拉取+计算」的规模。
    starvation_threshold: 任务在系统中等待超过该秒数后，邻近性/保留项权重退化为 0，
                      只按最早预计完成时间指派，保证有空闲冷节点时任务必然被接走。
    """

    name: str = "wait-aware"
    retention_weight: float = 0.1
    planning_horizon: float = 60.0
    starvation_threshold: float = 120.0
    max_queue_depth: int = 32

    def score(
        self,
        task: Task,
        view: NodeView,
        entries: list[EntryView],
        segments: dict[str, Segment],
        now: float,
    ) -> tuple[float, dict[str, float]]:
        pull, savings, _nominal = expected_pull_seconds(
            entries, segments, view.pull_bandwidth
        )
        wait = max(0.0, view.projected_free_at - now)
        completion = wait + pull + task.compute_seconds

        # 保留代价：规划期内该节点当前持有段的保留费率 × 规划时长，再按权重折算。
        # 热节点持有段多、费率高，这项成本惩罚「继续把作业压给已满的热节点」，
        # 让「换冷节点重拉」与「占用热节点缓存」之间的权衡显式化。
        retention = (
            view.held_retention_rate
            * self.planning_horizon
            * self.retention_weight
        )

        waited = now - task.arrival
        if waited >= self.starvation_threshold:
            # 防饿死：只认完成时间，冷节点空闲时 wait=0 必然胜出
            score = completion
        else:
            score = completion + retention
        return score, {"pull": pull, "savings": savings, "wait": wait,
                       "retention": retention}
