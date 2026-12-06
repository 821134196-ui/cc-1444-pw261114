"""运行指标汇总与两种策略的对照报告。"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from .directory import CacheDirectory
from .node import NodeRuntime
from .runtime import TaskRecord


@dataclass(frozen=True)
class RunMetrics:
    policy: str
    tasks_total: int
    tasks_completed: int
    tasks_started: int
    tasks_unassigned: int
    makespan: float
    mean_completion: float
    p95_completion: float
    max_completion: float
    mean_queue_wait: float
    max_queue_wait: float
    total_pull_seconds: float
    total_retention_cost: float
    retention_prewarmed: float
    retention_pulled: float
    cache_hits: int
    stale_misses: int
    present_misses: int
    restart_misses: int
    max_queue_depth: int
    overturned_present: int
    overturned_stale: int

    @property
    def liveness_ok(self) -> bool:
        """无饿死：窗口内每个作业都被某个节点接走并启动（没有无限推迟）。

        窗口硬截断时，最后几个作业可能已启动但未及计算完成，这属于窗口效应，
        不是饿死；真正的饿死是任务始终没有节点可去（tasks_unassigned）或永未启动。
        """
        return (
            self.tasks_unassigned == 0
            and self.tasks_started == self.tasks_total
        )

    def as_row(self) -> dict[str, float | str | int | bool]:
        return {
            "policy": self.policy,
            "tasks_total": self.tasks_total,
            "tasks_completed": self.tasks_completed,
            "tasks_started": self.tasks_started,
            "tasks_unassigned": self.tasks_unassigned,
            "liveness_ok": self.liveness_ok,
            "makespan": round(self.makespan, 3),
            "mean_completion": round(self.mean_completion, 3),
            "p95_completion": round(self.p95_completion, 3),
            "max_completion": round(self.max_completion, 3),
            "mean_queue_wait": round(self.mean_queue_wait, 3),
            "max_queue_wait": round(self.max_queue_wait, 3),
            "total_pull_seconds": round(self.total_pull_seconds, 3),
            "total_retention_cost": round(self.total_retention_cost, 3),
            "retention_prewarmed": round(self.retention_prewarmed, 3),
            "retention_pulled": round(self.retention_pulled, 3),
            "cache_hits": self.cache_hits,
            "stale_misses": self.stale_misses,
            "present_misses": self.present_misses,
            "restart_misses": self.restart_misses,
            "max_queue_depth": self.max_queue_depth,
            "overturned_present": self.overturned_present,
            "overturned_stale": self.overturned_stale,
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def summarize(
    policy: str,
    records: dict[str, TaskRecord],
    nodes: list[NodeRuntime],
    directory: CacheDirectory,
    submitted: int,
    peak_depths: dict[str, int] | None = None,
    exclude_task_ids: frozenset[str] = frozenset(),
) -> RunMetrics:
    counted = [
        r for r in records.values()
        if r.task.task_id not in exclude_task_ids
    ]
    completed = [r for r in counted if r.completed_at is not None]
    started = [r for r in counted if r.started_at is not None]
    unassigned = [r for r in counted if r.node_id is None]
    # 已分派进某节点队列、但窗口截止仍未轮到启动 = 被无限推迟（饿死）
    starved_queued = [
        r for r in counted
        if r.node_id is not None and r.started_at is None
    ]
    completions = [r.completion_time for r in completed]
    waits = [r.queue_wait for r in completed]
    return RunMetrics(
        policy=policy,
        tasks_total=submitted,
        tasks_completed=len(completed),
        tasks_started=len(started),
        tasks_unassigned=len(unassigned) + len(starved_queued),
        makespan=max((r.completed_at for r in completed), default=0.0),
        mean_completion=statistics.fmean(completions) if completions else 0.0,
        p95_completion=_percentile(completions, 0.95),
        max_completion=max(completions, default=0.0),
        mean_queue_wait=statistics.fmean(waits) if waits else 0.0,
        max_queue_wait=max(waits, default=0.0),
        total_pull_seconds=sum(r.pull_seconds for r in completed),
        total_retention_cost=sum(n.retention_cost for n in nodes),
        retention_prewarmed=sum(n.retention_cost_prewarmed for n in nodes),
        retention_pulled=sum(n.retention_cost_pulled for n in nodes),
        cache_hits=sum(len(r.hits) for r in completed),
        stale_misses=sum(len(r.stale_misses) for r in completed),
        present_misses=sum(len(r.present_misses) for r in completed),
        restart_misses=sum(len(r.restart_misses) for r in completed),
        max_queue_depth=max(peak_depths.values(), default=0) if peak_depths else 0,
        overturned_present=directory.overturned_present,
        overturned_stale=directory.overturned_stale,
    )


def compare_runs(runs: list[RunMetrics]) -> str:
    """生成纯邻近性 vs 带等待预估的对照表（纯文本）。"""
    rows = [r.as_row() for r in runs]
    keys = [
        ("tasks_completed", "窗口内完成作业数"),
        ("tasks_started", "已启动作业数"),
        ("tasks_unassigned", "饿死作业数(未启动)"),
        ("liveness_ok", "无饿死(全部启动)"),
        ("makespan", "总完成时刻 makespan(s)"),
        ("mean_completion", "平均完成时间(s)"),
        ("p95_completion", "P95 完成时间(s)"),
        ("max_completion", "最大完成时间(s)"),
        ("mean_queue_wait", "平均排队等待(s)"),
        ("max_queue_wait", "最大排队等待(s)"),
        ("max_queue_depth", "节点峰值队列深度"),
        ("total_pull_seconds", "总拉取耗时(s)"),
        ("total_retention_cost", "总缓存保留成本"),
        ("retention_prewarmed", "  其中预热段占用"),
        ("retention_pulled", "  其中重拉段占用"),
        ("cache_hits", "缓存命中段次"),
        ("stale_misses", "STALE 失效段次"),
        ("present_misses", "PRESENT 失效段次"),
        ("restart_misses", "重启丢失段次"),
        ("overturned_stale", "STALE 声明被反馈推翻"),
        ("overturned_present", "PRESENT 声明被反馈推翻"),
    ]
    headers = [r.policy for r in runs]
    width = max(28, max(len(h) for h in headers) + 2)
    lines = ["指标".ljust(26) + "".join(h.ljust(width) for h in headers)]
    lines.append("-" * (26 + width * len(headers)))
    for key, label in keys:
        cells = "".join(str(row[key]).ljust(width) for row in rows)
        lines.append(label.ljust(26) + cells)
    return "\n".join(lines)
