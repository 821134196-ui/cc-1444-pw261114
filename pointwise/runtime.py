"""离散事件仿真内核与启动端反馈回路。

事件类型：
  ARRIVAL           任务到达，触发一轮调度
  PULL_SEGMENT_DONE 某节点完成一个缺失段的拉取（随后 LRU 装入，可能驱逐）
  COMPUTE_DONE      任务计算完成，节点接走队列中的下一个任务
  HEARTBEAT         节点上报当前缓存，目录对账并续期
  RESTART           容器重启，本地缓存清空（目录条目老化为 STALE）

关键回路：任务真正在节点上启动时，启动端逐段打开本地缓存，把「目录说有、
实际已消失」的段作为观察反馈回传目录；目录立刻修正状态，后续指派不再重复踩坑。
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Optional

from .directory import CacheDirectory
from .models import ObservationKind, Presence, Segment, Task
from .node import NodeRuntime
from .scheduler import Assignment, NodeView, SchedulingPolicy


@dataclass
class TaskRecord:
    """一个任务从到达到完成的全链路记录。"""

    task: Task
    node_id: Optional[str] = None
    assigned_at: Optional[float] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    expected_completion_at_assign: Optional[float] = None
    score_at_assign: Optional[float] = None
    pull_seconds: float = 0.0
    pulls: list[str] = field(default_factory=list)
    hits: list[str] = field(default_factory=list)
    stale_misses: list[str] = field(default_factory=list)
    present_misses: list[str] = field(default_factory=list)
    restart_misses: list[str] = field(default_factory=list)

    @property
    def queue_wait(self) -> float:
        if self.started_at is None:
            return float("nan")
        return self.started_at - self.task.arrival

    @property
    def completion_time(self) -> float:
        if self.completed_at is None:
            return float("nan")
        return self.completed_at - self.task.arrival

    @property
    def miss_count(self) -> int:
        return len(self.pulls)


@dataclass
class _QueuedTask:
    task: Task
    est_duration: float  # 入队时按目录期望估计的占用时长


@dataclass
class _NodeState:
    runtime: NodeRuntime
    queue: list[_QueuedTask] = field(default_factory=list)
    active: Optional[Task] = None
    active_end: Optional[float] = None
    peak_depth: int = 0

    @property
    def depth(self) -> int:
        return len(self.queue) + (1 if self.active is not None else 0)


_ARRIVAL = "ARRIVAL"
_PULL_DONE = "PULL_SEGMENT_DONE"
_COMPUTE_DONE = "COMPUTE_DONE"
_HEARTBEAT = "HEARTBEAT"
_RESTART = "RESTART"

# 公开的事件类型常量，供外部编排（如延迟心跳）使用
HEARTBEAT = _HEARTBEAT


class Simulation:
    """绑定目录、节点与一个指派策略的离散事件仿真器。"""

    def __init__(
        self,
        directory: CacheDirectory,
        nodes: list[NodeRuntime],
        policy: SchedulingPolicy,
        segments: dict[str, Segment],
        heartbeat_interval: Optional[float] = None,
        initial_heartbeat: bool = True,
        skip_initial_heartbeat: frozenset[str] = frozenset(),
        starvation_idle_limit: int = 4,
    ) -> None:
        self.directory = directory
        self.nodes = nodes
        self.policy = policy
        self.segments = segments
        self.heartbeat_interval = heartbeat_interval
        self.initial_heartbeat = initial_heartbeat
        self.skip_initial_heartbeat = set(skip_initial_heartbeat)
        # 连续多少个无推进事件后判定为饿死收束（心跳只重投自身，不改变调度可行性）
        self.starvation_idle_limit = starvation_idle_limit
        self._states: dict[str, _NodeState] = {n.node_id: _NodeState(n) for n in nodes}
        self._heap: list[tuple[float, int, str, dict]] = []
        self._seq = itertools.count()
        self._now = 0.0
        self._pending: list[Task] = []
        self._records: dict[str, TaskRecord] = {}
        self._assignments: list[Assignment] = []

    # ------------------------------------------------------------ 事件投递

    def _post(self, at: float, kind: str, payload: dict) -> None:
        heapq.heappush(self._heap, (at, next(self._seq), kind, payload))

    def submit(self, task: Task) -> None:
        self._post(task.arrival, _ARRIVAL, {"task": task})

    def preload_on_node(self, task: Task, node_id: str) -> None:
        """把预置负载直接放到指定节点上启动（不经过调度策略选择）。"""
        if task.arrival != self._now:
            raise ValueError("预置任务的到达时刻必须等于仿真起点")
        self._records.setdefault(task.task_id, TaskRecord(task=task))
        # 预置任务全部命中本地缓存，无拉取，占用时长即计算时长
        self._enqueue(task, node_id, est_pull=0.0)

    def schedule_restart(self, node_id: str, at: float) -> None:
        self._post(at, _RESTART, {"node_id": node_id})

    @property
    def now(self) -> float:
        return self._now

    @property
    def records(self) -> dict[str, TaskRecord]:
        return self._records

    @property
    def assignments(self) -> list[Assignment]:
        return self._assignments

    # ------------------------------------------------------------ 节点投影视图

    def _node_views(self, now: float) -> list[NodeView]:
        views: list[NodeView] = []
        for st in self._states.values():
            runtime = st.runtime
            base = st.active_end if st.active is not None and st.active_end is not None else now
            projected = base + sum(q.est_duration for q in st.queue)
            held_rate = sum(
                self.segments[seg].retention_per_s for seg in runtime.held_segments()
            )
            views.append(
                NodeView(
                    node_id=runtime.node_id,
                    busy=st.active is not None,
                    projected_free_at=projected,
                    queue_depth=st.depth,
                    capacity_mb=runtime.capacity_mb,
                    used_mb=runtime.used_bytes(),
                    held_retention_rate=held_rate,
                    pull_bandwidth=runtime.pull_bandwidth,
                )
            )
        return views

    # ------------------------------------------------------------ 调度 pass

    def _scheduling_pass(self) -> None:
        self._pending.sort(key=lambda t: (t.arrival, t.task_id))
        remaining: list[Task] = []
        for task in self._pending:
            views = self._node_views(self._now)
            assignment = self.policy.schedule(
                task, views, self.directory, self.segments, self._now
            )
            if assignment is None:
                remaining.append(task)
                continue
            self._assignments.append(assignment)
            record = self._records.setdefault(task.task_id, TaskRecord(task=task))
            record.node_id = assignment.node_id
            record.assigned_at = self._now
            record.score_at_assign = assignment.score
            record.expected_completion_at_assign = assignment.expected_completion
            self._enqueue(task, assignment.node_id, assignment.estimated_pull)
        self._pending = remaining

    def _enqueue(self, task: Task, node_id: str, est_pull: float) -> None:
        st = self._states[node_id]
        est_duration = est_pull + task.compute_seconds
        was_idle = st.active is None
        st.queue.append(_QueuedTask(task, est_duration))
        st.peak_depth = max(st.peak_depth, st.depth)
        if was_idle:
            self._launch_next(node_id)

    def peak_queue_depths(self) -> dict[str, int]:
        return {node_id: st.peak_depth for node_id, st in self._states.items()}

    # ------------------------------------------------------------ 启动与执行

    def _launch_next(self, node_id: str) -> None:
        st = self._states[node_id]
        if st.active is not None or not st.queue:
            return
        queued = st.queue.pop(0)
        task = queued.task
        node = st.runtime
        now = self._now
        # 启动端：逐段检查本地缓存，生成观察并立刻回传目录（反馈闭环）
        expected = {
            seg: self.directory.lookup(node_id, seg, now).presence
            for seg in task.segment_ids
        }
        observations = node.launch_check(task, now, expected)
        self.directory.apply_observations(observations)

        record = self._records.setdefault(task.task_id, TaskRecord(task=task))
        record.started_at = now
        missing: list[str] = []
        for obs in observations:
            if obs.is_hit:
                record.hits.append(obs.seg_id)
                continue
            missing.append(obs.seg_id)
            # 两个正交维度：丢失原因（重启/驱逐）与目录此前的软状态声明
            if obs.kind is ObservationKind.MISSING_RESTART:
                record.restart_misses.append(obs.seg_id)
            if obs.expected is Presence.PRESENT:
                record.present_misses.append(obs.seg_id)
            elif obs.expected is Presence.STALE:
                record.stale_misses.append(obs.seg_id)

        st.active = task
        if missing:
            # 串行拉取：只投第一个，后续在完成事件里链式投递。
            # active_end 先按标称拉取量估算，真实完成事件以实际段计时为准。
            est_pull = sum(node.pull_duration(seg_id) for seg_id in missing)
            st.active_end = now + est_pull + task.compute_seconds
            self._post(
                now,
                _PULL_DONE,
                {"node_id": node_id, "task": task,
                 "remaining": missing, "pulled": []},
            )
        else:
            st.active_end = now + task.compute_seconds
            self._post(
                now + task.compute_seconds,
                _COMPUTE_DONE,
                {"node_id": node_id, "task": task},
            )

    def _on_pull_done(self, payload: dict) -> None:
        node_id: str = payload["node_id"]
        task: Task = payload["task"]
        remaining: list[str] = payload["remaining"]
        pulled: list[str] = payload["pulled"]
        st = self._states[node_id]
        node = st.runtime
        seg_id = remaining[0]
        duration = node.pull_duration(seg_id)
        finish_at = self._now + duration
        node._settle(finish_at)
        node.load_segment(seg_id, finish_at, pulled=True)  # LRU 装入，可能触发驱逐
        pulled.append(seg_id)
        record = self._records[task.task_id]
        record.pull_seconds += duration
        record.pulls.append(seg_id)
        rest = remaining[1:]
        if rest:
            self._post(
                finish_at, _PULL_DONE,
                {"node_id": node_id, "task": task,
                 "remaining": rest, "pulled": pulled},
            )
        else:
            st.active_end = finish_at + task.compute_seconds
            self._post(
                finish_at + task.compute_seconds,
                _COMPUTE_DONE,
                {"node_id": node_id, "task": task},
            )

    def _on_compute_done(self, payload: dict) -> None:
        node_id: str = payload["node_id"]
        task: Task = payload["task"]
        st = self._states[node_id]
        node = st.runtime
        node._settle(self._now)
        st.active = None
        st.active_end = None
        record = self._records[task.task_id]
        record.completed_at = self._now
        # 节点腾出，立刻接走排队中的下一个任务
        self._launch_next(node_id)
        # 深度上限可能曾挡住待分派任务，重试
        self._scheduling_pass()

    def _on_heartbeat(self, payload: dict) -> None:
        node_id: str = payload["node_id"]
        node = self._states[node_id].runtime
        node._settle(self._now)
        self.directory.heartbeat(node_id, node.held_segments(), self._now)
        if self.heartbeat_interval is not None:
            self._post(
                self._now + self.heartbeat_interval, _HEARTBEAT, {"node_id": node_id}
            )

    def _on_restart(self, payload: dict) -> None:
        node_id: str = payload["node_id"]
        st = self._states[node_id]
        if st.active is not None or st.queue:
            raise RuntimeError(
                f"节点 {node_id} 重启时仍有在途任务，请把重启安排在空闲时刻"
            )
        node = st.runtime
        node.restart(at=self._now)
        self.directory.mark_node_restarted(node_id, self._now)

    # ------------------------------------------------------------ 主循环

    def run(
        self,
        until: Optional[float] = None,
        drain_in_flight: bool = True,
    ) -> dict[str, TaskRecord]:
        """运行仿真。

        until: 观察窗口截止时刻。
               drain_in_flight=True（默认）：窗口外到达不受理，已受理作业跑完；
               drain_in_flight=False：窗口一到立即停止，仍在排队/运行的作业
               如实保留为未完成——用于量化「被无限推迟」的作业。
        """
        # 初始心跳：预热目录，使初始缓存分布成为 PRESENT（外部已预热/已重启时可跳过）
        if self.initial_heartbeat:
            for node in self.nodes:
                if node.node_id in self.skip_initial_heartbeat:
                    continue
                self.directory.heartbeat(
                    node.node_id, node.held_segments(), self._now
                )
        if self.heartbeat_interval is not None:
            for node in self.nodes:
                self._post(
                    self.heartbeat_interval, _HEARTBEAT,
                    {"node_id": node.node_id},
                )

        # 预置任务（不经 ARRIVAL 事件）+ 事件流中的到达任务
        total = len(self._records) + sum(
            1 for ev in self._heap if ev[2] == _ARRIVAL
        )
        idle_events = 0  # 连续「无作业可推进」的事件数，用于饿死收束
        while self._heap:
            at, _seq, kind, payload = heapq.heappop(self._heap)
            if until is not None and at > until:
                if not drain_in_flight:
                    self._now = until
                    break
                # 排干模式：窗口外到达不受理，其余在途事件继续
                if kind == _ARRIVAL:
                    task: Task = payload["task"]
                    self._records.setdefault(task.task_id, TaskRecord(task=task))
                    continue
            self._now = at
            before_pending = len(self._pending)
            if kind == _ARRIVAL:
                task = payload["task"]
                self._records.setdefault(task.task_id, TaskRecord(task=task))
                self._pending.append(task)
                self._scheduling_pass()
            elif kind == _PULL_DONE:
                self._on_pull_done(payload)
            elif kind == _COMPUTE_DONE:
                self._on_compute_done(payload)
            elif kind == _HEARTBEAT:
                self._on_heartbeat(payload)
            elif kind == _RESTART:
                self._on_restart(payload)
            else:
                raise AssertionError(f"未知事件类型 {kind}")

            completed = sum(
                1 for r in self._records.values()
                if r.completed_at is not None
            )
            if not self._pending and completed == total and self._no_active_work():
                break
            # 存在未分派任务且本轮没有任何作业被推进：只可能是队列上限导致的饿死，
            # 继续跑心跳不会改变结果，收束并把未完成任务如实留在记录里
            if self._pending and len(self._pending) == before_pending \
                    and not self._active_pull_or_compute(kind):
                idle_events += 1
                if idle_events >= self.starvation_idle_limit:
                    break
            else:
                idle_events = 0

        for node in self.nodes:
            node.close(self._now)
        return dict(self._records)

    def _active_pull_or_compute(self, kind: str) -> bool:
        return kind in (_PULL_DONE, _COMPUTE_DONE)

    def _no_active_work(self) -> bool:
        return all(
            st.active is None and not st.queue for st in self._states.values()
        )
