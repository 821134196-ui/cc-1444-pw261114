"""验证场景：空闲冷节点 + 忙碌热节点，外加一台重启产生 STALE 报告的节点。

布局：
- 段是异构的：s1..s4 便宜（拉取 6s），x1..x3 昂贵（拉取 60s，10 倍体量与代价）；
- 热节点 hot-1 预热了全部段且容量刚够放下它们，作业到达后天然排长队；
- 两台冷节点 cold-1/cold-2 缓存全空、完全空闲，只能现拉；
- stale-1 曾缓存 x3，容器在仿真早期重启，目录里的报告老化为 STALE——
  启动端真正打开缓存时会发现段已消失并反馈，目录随后修正概率与状态；
- 12 个同构作业按固定节奏到达，输入全部为 {s1..s4, x1..x3}。

两种策略跑完全相同的到达流，对照完成时间、排队、拉取与保留代价。
"""

from __future__ import annotations

from dataclasses import dataclass

from .directory import CacheDirectory
from .metrics import RunMetrics, summarize
from .models import Segment, Task
from .node import NodeRuntime
from .runtime import HEARTBEAT, Simulation
from .scheduler import ProximityPolicy, SchedulingPolicy, WaitAwarePolicy


CHEAP_IDS = ("s1", "s2", "s3", "s4")
EXPENSIVE_IDS = ("x1", "x2", "x3")
ALL_IDS = CHEAP_IDS + EXPENSIVE_IDS


@dataclass(frozen=True)
class Scenario:
    segments: dict[str, Segment]
    tasks: list[Task]
    blocker: Task | None
    ttl: float
    heartbeat_interval: float
    restart_at: float
    run_until: float
    node_specs: tuple[tuple[str, float, tuple[str, ...]], ...]


def build_scenario(
    n_tasks: int = 20,
    arrival_gap: float = 3.0,
    ttl: float = 8.0,
    heartbeat_interval: float = 4.0,
    restart_at: float = 0.0,
) -> Scenario:
    """构造确定性场景（不使用随机数，两条策略的输入完全一致）。"""
    segments: dict[str, Segment] = {}
    for seg_id in CHEAP_IDS:
        segments[seg_id] = Segment(
            seg_id=seg_id, size_mb=20.0, pull_seconds=3.0, retention_per_s=0.02
        )
    for seg_id in EXPENSIVE_IDS:
        segments[seg_id] = Segment(
            seg_id=seg_id, size_mb=200.0, pull_seconds=30.0, retention_per_s=0.2
        )

    tasks = [
        Task(
            task_id=f"job-{i:02d}",
            segment_ids=ALL_IDS,
            compute_seconds=10.0,
            arrival=i * arrival_gap,
        )
        for i in range(n_tasks)
    ]
    # 阻塞任务：t=0 先占住热节点，计算时间贯穿整个观察窗口，
    # 使热节点在窗口内对作业队列始终不可用——纯邻近性只会看到它的满分缓存。
    blocker = Task(
        task_id="blocker",
        segment_ids=ALL_IDS,
        compute_seconds=float(n_tasks) * arrival_gap + 700.0,
        arrival=0.0,
    )

    # (节点 id, 容量 MB, 预热持有的段)
    node_specs = (
        ("hot-1", 4 * 20.0 + 3 * 200.0, ALL_IDS),       # 忙碌热节点：全段预热
        ("cold-1", 4 * 20.0 + 3 * 200.0, ()),           # 空闲冷节点
        ("cold-2", 4 * 20.0 + 3 * 200.0, ()),           # 空闲冷节点
        ("stale-1", 4 * 20.0 + 3 * 200.0, ("x3",)),     # 重启后报告变 STALE
    )
    return Scenario(
        segments=segments,
        tasks=tasks,
        blocker=blocker,
        ttl=ttl,
        heartbeat_interval=heartbeat_interval,
        restart_at=restart_at,
        # 观察窗口取在热节点阻塞任务结束之前：等待预估策略靠冷节点已启动全部作业，
        # 纯邻近策略的作业此时仍全部卡在热节点队列里（一个都没启动）——
        # 这正是「只看邻近性会把作业无限推迟」的可观测证据
        run_until=float(n_tasks) * arrival_gap + 360.0,
        node_specs=node_specs,
    )


def _build_runtime(
    scenario: Scenario, policy: SchedulingPolicy
) -> tuple[Simulation, CacheDirectory, list[NodeRuntime]]:
    directory = CacheDirectory(ttl=scenario.ttl)
    nodes: list[NodeRuntime] = []
    for node_id, capacity, prewarmed in scenario.node_specs:
        node = NodeRuntime(
            node_id=node_id,
            capacity_mb=capacity,
            segments=scenario.segments,
        )
        for seg_id in prewarmed:
            node.load_segment(seg_id, now=0.0)
        nodes.append(node)
    sim = Simulation(
        directory=directory,
        nodes=nodes,
        policy=policy,
        segments=scenario.segments,
        heartbeat_interval=scenario.heartbeat_interval,
    )
    # 先让目录建立全部预热条目的 PRESENT 视图（等价于节点上线心跳）
    for node in nodes:
        directory.heartbeat(node.node_id, node.held_segments(), at=0.0)
    # 阻塞任务只投给热节点：预置进热节点并立即启动，不经过策略选择
    if scenario.blocker is not None:
        sim.preload_on_node(scenario.blocker, "hot-1")
    # stale-1 在首个作业到达前重启：本地缓存清空，目录条目老化为 STALE。
    # 该节点下一次心跳安排在 TTL 之后，保证 STALE 窗口在作业启动时仍然有效，
    # 由启动端观察（而非心跳对账）首先发现段已消失。
    sim.directory.mark_node_restarted("stale-1", scenario.restart_at)
    sim._states["stale-1"].runtime.restart(at=scenario.restart_at)
    sim._post(
        scenario.ttl + scenario.heartbeat_interval,
        HEARTBEAT,
        {"node_id": "stale-1"},
    )
    # 关闭仿真器自带的初始心跳，避免它用重启后的空缓存覆盖 STALE 视图
    sim.initial_heartbeat = False
    for task in scenario.tasks:
        sim.submit(task)
    return sim, directory, nodes


def run_scenario(
    scenario: Scenario, policy: SchedulingPolicy
) -> tuple[RunMetrics, dict[str, "object"]]:
    sim, directory, nodes = _build_runtime(scenario, policy)
    # 硬窗口：截止时刻仍在排队/运行的作业计为未完成，量化无限推迟
    records = sim.run(until=scenario.run_until, drain_in_flight=False)
    exclude = frozenset({scenario.blocker.task_id}) if scenario.blocker else frozenset()
    metrics = summarize(
        policy=policy.name,
        records=records,
        nodes=nodes,
        directory=directory,
        submitted=len(scenario.tasks),
        peak_depths=sim.peak_queue_depths(),
        exclude_task_ids=exclude,
    )
    detail = {
        "records": records,
        "directory": directory,
        "nodes": nodes,
        "assignments": sim.assignments,
    }
    return metrics, detail


def run_both(
    scenario: Scenario | None = None,
) -> tuple[Scenario, list[RunMetrics], dict[str, dict]]:
    """同一到达流分别用两种策略跑，返回场景、指标与明细。"""
    scenario = scenario or build_scenario()
    node_order = tuple(spec[0] for spec in scenario.node_specs)
    policies: list[SchedulingPolicy] = [
        # 纯邻近性：无队列上限保护，只认缓存邻近性。热节点被阻塞任务占住后，
        # 全部作业仍无限堆进它的队列——冷节点再空闲也不会被选中（饿死）。
        ProximityPolicy(tie_order=node_order, max_queue_depth=10**9),
        # 等待预估：等待时间进入打分，冷节点零等待必然分流；防饿死阈值兜底
        WaitAwarePolicy(max_queue_depth=32, starvation_threshold=120.0),
    ]
    runs: list[RunMetrics] = []
    details: dict[str, dict] = {}
    for policy in policies:
        metrics, detail = run_scenario(scenario, policy)
        runs.append(metrics)
        details[policy.name] = detail
    return scenario, runs, details
