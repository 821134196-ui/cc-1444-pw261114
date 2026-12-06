"""缓存目录服务。

目录是节点本地缓存的「软视图」：节点周期性心跳上报自己持有的段，目录按 TTL
维护 PRESENT / STALE / MISSING 三种状态。缓存报告可能在容器真正启动之前就过期，
因此目录不假装自己全知——STALE 条目附带一个由观察反馈持续修正的命中概率。

反馈闭环：启动端实际打开本地缓存后，把 HIT / MISSING_EVICTED / MISSING_RESTART /
CONFIRMED_MISSING 观察回传，目录据此：
  1. 立即把被推翻的条目改成事实状态（后续指派不再踩同一个坑）；
  2. 更新该节点 STALE 条目的 Beta-伯努利后验命中概率。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .models import Observation, ObservationKind, Presence


@dataclass
class _Entry:
    seg_id: str
    node_id: str
    last_seen: float          # 最近一次心跳确认持有该段的时刻
    ttl: float
    confirmed_missing: bool = False  # 心跳对账或启动端观察确认已不存在

    def state_at(self, now: float) -> Presence:
        if self.confirmed_missing:
            return Presence.MISSING
        if now - self.last_seen <= self.ttl:
            return Presence.PRESENT
        return Presence.STALE


@dataclass(frozen=True)
class EntryView:
    """暴露给调度器的只读条目视图。"""

    node_id: str
    seg_id: str
    presence: Presence
    age: float
    stale_hit_prob: float


class CacheDirectory:
    """按节点维护段缓存条目的软状态目录。

    ttl: 心跳报告在多少秒内视为 PRESENT；超时降级为 STALE 而非直接删除，
         因为「曾经有、且没人确认它没了」与「确认没有」信息量不同。
    stale_prior_alpha / beta: STALE 命中概率的 Beta(alpha, beta) 先验，
         默认无信息先验 Beta(1,1)，观察反馈逐节点更新后验。
    """

    def __init__(
        self,
        ttl: float,
        stale_prior_alpha: float = 1.0,
        stale_prior_beta: float = 1.0,
    ) -> None:
        if ttl <= 0:
            raise ValueError("ttl 必须为正")
        self._ttl = ttl
        self._prior_a = stale_prior_alpha
        self._prior_b = stale_prior_beta
        # (node_id, seg_id) -> _Entry
        self._entries: dict[tuple[str, str], _Entry] = {}
        # 每个节点的 STALE 观察计数：alpha 记 HIT，beta 记 STALE 下的缺失
        self._stale_hits: dict[str, float] = {}
        self._stale_misses: dict[str, float] = {}
        # 已重启、尚未重新上报心跳的节点：其 STALE 条目保持软状态，
        # 不被心跳对账提前改成事实 MISSING，直到启动端观察或节点重新上报
        self._restarted_pending: set[str] = set()
        # 反馈审计计数
        self.observations_applied = 0
        self.overturned_present = 0   # 目录称 PRESENT 却发现段已消失的次数
        self.overturned_stale = 0

    # ------------------------------------------------------------------ 心跳

    def heartbeat(self, node_id: str, held_seg_ids: Iterable[str], at: float) -> None:
        """节点上报当前持有的段集合，目录做对账。

        - 上报集合中的段：刷新/建立 PRESENT 条目，并解除此前的缺失确认；
        - 节点曾持有、本次不在集合中的段：确认为 MISSING（LRU 驱逐的权威来源）。
        未知节点的全新心跳直接建立条目，等价于节点上线。
        """
        held = set(held_seg_ids)
        # 节点重新上报即视为恢复：解除重启挂起，正常对账
        self._restarted_pending.discard(node_id)
        known_for_node = {
            seg for (n, seg) in self._entries if n == node_id
        }
        for seg_id in held:
            key = (node_id, seg_id)
            entry = self._entries.get(key)
            if entry is None:
                self._entries[key] = _Entry(seg_id, node_id, at, self._ttl)
            else:
                entry.last_seen = at
                entry.confirmed_missing = False
        for seg_id in known_for_node - held:
            # 重启挂起期间不做对账：STALE 条目保留给启动端观察去裁决，
            # 避免心跳抢在容器启动前把「可能还在」改成「确认没有」
            if node_id in self._restarted_pending:
                continue
            # 心跳明确不再持有：驱逐是事实，不再是猜测
            self._entries[(node_id, seg_id)].confirmed_missing = True

    def mark_node_restarted(self, node_id: str, at: float) -> None:
        """节点容器重启：本地缓存全部丢失，但目录此刻尚未收到新心跳。

        已有条目无条件老化到 TTL 之外（立刻进入 STALE），模拟
        「缓存报告在容器启动之前过期」；条目不直接删除，以便调度器看到
        带概率的 STALE 视图，而不是把重启误当成从未缓存过。
        """
        for (n, _), entry in self._entries.items():
            if n == node_id:
                entry.last_seen = at - self._ttl - 1e-9
                entry.confirmed_missing = False
        self._restarted_pending.add(node_id)

    # ------------------------------------------------------------------ 查询

    def lookup(self, node_id: str, seg_id: str, now: float) -> EntryView:
        entry = self._entries.get((node_id, seg_id))
        if entry is None:
            # 目录从未听说过该条目：按确认缺失处理，命中概率为 0
            return EntryView(node_id, seg_id, Presence.MISSING, math.inf, 0.0)
        presence = entry.state_at(now)
        age = now - entry.last_seen
        if presence is Presence.MISSING:
            prob = 0.0
        elif presence is Presence.PRESENT:
            prob = 1.0
        else:
            prob = self.stale_hit_prob(node_id)
        return EntryView(node_id, seg_id, presence, age, prob)

    def view_for(self, node_id: str, seg_ids: Iterable[str], now: float) -> list[EntryView]:
        return [self.lookup(node_id, seg, now) for seg in seg_ids]

    def stale_hit_prob(self, node_id: str) -> float:
        """该节点 STALE 条目的后验命中概率 E[Beta(a+hits, b+misses)]。"""
        a = self._prior_a + self._stale_hits.get(node_id, 0.0)
        b = self._prior_b + self._stale_misses.get(node_id, 0.0)
        return a / (a + b)

    def held_segments(self, node_id: str, now: float) -> set[str]:
        """当前对该节点 PRESENT 的段集合（仿真断言用）。"""
        return {
            seg
            for (n, seg), entry in self._entries.items()
            if n == node_id and entry.state_at(now) is Presence.PRESENT
        }

    # ------------------------------------------------------------------ 反馈

    def apply_observation(self, obs: Observation) -> None:
        """接收一个启动端观察并修正目录状态。"""
        self.observations_applied += 1
        key = (obs.node_id, obs.seg_id)
        entry = self._entries.get(key)

        if obs.kind is ObservationKind.HIT:
            if obs.expected is Presence.STALE:
                # STALE 判断被事实肯定：增强该节点的 STALE 命中后验
                self._stale_hits[obs.node_id] = self._stale_hits.get(obs.node_id, 0.0) + 1.0
            self._restarted_pending.discard(obs.node_id)
            if entry is not None:
                entry.last_seen = obs.at
                entry.confirmed_missing = False
            else:
                self._entries[key] = _Entry(obs.seg_id, obs.node_id, obs.at, self._ttl)
            return

        if obs.kind is ObservationKind.CONFIRMED_MISSING:
            if entry is not None:
                entry.confirmed_missing = True
            return

        # MISSING_EVICTED / MISSING_RESTART：目录的乐观声明被事实推翻
        self._restarted_pending.discard(obs.node_id)
        if obs.expected is Presence.PRESENT:
            self.overturned_present += 1
        elif obs.expected is Presence.STALE:
            self.overturned_stale += 1
            self._stale_misses[obs.node_id] = self._stale_misses.get(obs.node_id, 0.0) + 1.0

        if entry is None:
            self._entries[key] = _Entry(
                obs.seg_id, obs.node_id, obs.at - self._ttl - 1e-9, self._ttl,
                confirmed_missing=True,
            )
        else:
            entry.confirmed_missing = True

    def apply_observations(self, observations: Iterable[Observation]) -> None:
        for obs in observations:
            self.apply_observation(obs)

    # ------------------------------------------------------------------ 审计

    def counts(self) -> dict[Presence, int]:
        """各状态条目数（按当前时刻近似，主要供测试与报告使用）。"""
        now = 0.0
        for entry in self._entries.values():
            now = max(now, entry.last_seen)
        out: dict[Presence, int] = {
            Presence.PRESENT: 0, Presence.STALE: 0, Presence.MISSING: 0,
        }
        for entry in self._entries.values():
            out[entry.state_at(now)] += 1
        return out
