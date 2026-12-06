"""节点运行时：本地 LRU 缓存、拉取、保留成本记账与重启。

节点不做调度决策，只负责本地缓存的事实：
- 容量受限，超容按 LRU 驱逐，热点节点上的段会被后来的段挤出缓存；
- 拉取串行（单块拉取带宽），拉多久由段自身的 pull_seconds 决定，贵段代价直接体现；
- 缓存中的每一段按秒累计保留成本（占盘/内存/管理开销）；
- 容器重启清空全部本地缓存——目录里的报告不会同步消失，于是出现 STALE 视图；
- 真正启动作业时逐段检查本地缓存，生成回传目录的观察反馈。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from .models import Observation, ObservationKind, Presence, Segment, Task


@dataclass
class NodeRuntime:
    node_id: str
    capacity_mb: float
    segments: dict[str, Segment]
    pull_bandwidth: float = 1.0  # 串行拉取，1.0 表示按段标称 pull_seconds 计时

    cache: OrderedDict[str, float] = field(default_factory=OrderedDict)  # seg_id -> size_mb
    pulled_segments: set[str] = field(default_factory=set)  # 本节点上曾重拉装入的段
    _last_settle: float = 0.0
    _retention_total: float = 0.0
    _retention_pulled: float = 0.0
    _restart_lost: set[str] = field(default_factory=set)
    restart_count: int = 0
    bytes_evicted: float = 0.0
    eviction_count: int = 0
    bytes_pulled: float = 0.0

    # ------------------------------------------------------------ 保留成本

    def _settle(self, now: float) -> None:
        """把上一结算点到 now 的保留成本入账。

        拉取完成事件可能在「未来」时刻结算，而事件循环的当前时刻仍在过去，
        因此 now 早于上次结算点时视为已结算，直接忽略（不回拨时钟）。
        保留成本拆成两部分：预热命中段的长期占用 vs 重拉段的临时占用。
        """
        if now <= self._last_settle:
            return
        dt = now - self._last_settle
        if dt > 0 and self.cache:
            rate_total = rate_pulled = 0.0
            for seg_id in self.cache:
                r = self.segments[seg_id].retention_per_s
                rate_total += r
                if seg_id in self.pulled_segments:
                    rate_pulled += r
            self._retention_total += rate_total * dt
            self._retention_pulled += rate_pulled * dt
        self._last_settle = now

    @property
    def retention_cost(self) -> float:
        return self._retention_total

    @property
    def retention_cost_pulled(self) -> float:
        return self._retention_pulled

    @property
    def retention_cost_prewarmed(self) -> float:
        return self._retention_total - self._retention_pulled

    # ------------------------------------------------------------ 缓存操作

    def has(self, seg_id: str) -> bool:
        return seg_id in self.cache

    def held_segments(self) -> tuple[str, ...]:
        return tuple(self.cache.keys())

    def used_bytes(self) -> float:
        return sum(self.cache.values())

    def pull_duration(self, seg_id: str) -> float:
        return self.segments[seg_id].pull_seconds / self.pull_bandwidth

    def load_segment(self, seg_id: str, now: float, pulled: bool = False) -> list[str]:
        """拉取完成后把段装入缓存，必要时 LRU 驱逐。返回被驱逐的段 id。

        pulled=True 表示该段是作业驱动的重新拉取（计入重拉段保留成本）；
        预热心跳装入的段 pulled=False，计入预热占用成本。
        """
        if seg_id in self.cache:
            self.cache.move_to_end(seg_id)
            if pulled:
                self.pulled_segments.add(seg_id)
            return []
        self._settle(now)
        seg = self.segments[seg_id]
        if seg.size_mb > self.capacity_mb:
            raise ValueError(
                f"段 {seg_id}（{seg.size_mb}MB）超过节点 {self.node_id} 容量"
            )
        evicted: list[str] = []
        while self.used_bytes() + seg.size_mb > self.capacity_mb and self.cache:
            old_id, old_size = self.cache.popitem(last=False)
            evicted.append(old_id)
            self.bytes_evicted += old_size
            self.eviction_count += 1
        self.cache[seg_id] = seg.size_mb
        self.bytes_pulled += seg.size_mb
        if pulled:
            self.pulled_segments.add(seg_id)
        self._restart_lost.discard(seg_id)
        self._last_settle = now
        return evicted

    def touch(self, seg_id: str) -> None:
        """作业实际使用某段，刷新 LRU 新鲜度。"""
        if seg_id in self.cache:
            self.cache.move_to_end(seg_id)

    def restart(self, at: float) -> list[str]:
        """容器重启：结算保留成本并清空本地缓存，返回丢失的段。"""
        self._settle(at)
        lost = list(self.cache.keys())
        self._restart_lost.update(lost)
        self.cache.clear()
        # 重启后重新装入的段一律视为重拉，不再算作预热占用
        self.pulled_segments.update(lost)
        self.restart_count += 1
        self._last_settle = at
        return lost

    def close(self, now: float) -> None:
        """仿真结束时结算最后一段保留成本。"""
        self._settle(now)

    # ------------------------------------------------------------ 启动检查

    def launch_check(
        self, task: Task, now: float, expected: dict[str, Presence]
    ) -> list[Observation]:
        """作业实际启动时逐段检查本地缓存，生成回传目录的观察。

        expected 是目录此前对每个段给出的状态；段确实还在则 HIT 并刷新 LRU，
        已消失则区分重启丢失与驱逐丢失，交由目录修正软状态。
        """
        observations: list[Observation] = []
        for seg_id in task.segment_ids:
            if seg_id in self.cache:
                self.touch(seg_id)
                kind = ObservationKind.HIT
            elif seg_id in self._restart_lost:
                kind = ObservationKind.MISSING_RESTART
            else:
                kind = ObservationKind.MISSING_EVICTED
            observations.append(
                Observation(
                    node_id=self.node_id,
                    seg_id=seg_id,
                    kind=kind,
                    at=now,
                    expected=expected[seg_id],
                )
            )
        return observations
