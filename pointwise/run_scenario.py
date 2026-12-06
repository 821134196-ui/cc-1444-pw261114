#!/usr/bin/env python3
"""场景运行入口：打印纯邻近性 vs 带等待预估的完成时间对照。

用法：
    python -m pointwise.run_scenario            # 文本对照表
    python -m pointwise.run_scenario --json     # 机器可读 JSON
    python -m pointwise.run_scenario --csv      # CSV 指标行
    python -m pointwise.run_scenario --tasks 20 --gap 4
"""

from __future__ import annotations

import argparse
import csv
import io
import json

from .metrics import compare_runs
from .scenarios import build_scenario, run_both


def main() -> None:
    parser = argparse.ArgumentParser(description="节点缓存目录与任务指派仿真")
    parser.add_argument("--tasks", type=int, default=20, help="作业数量")
    parser.add_argument("--gap", type=float, default=3.0, help="作业到达间隔(秒)")
    parser.add_argument("--ttl", type=float, default=8.0, help="目录 TTL(秒)")
    parser.add_argument("--heartbeat", type=float, default=4.0, help="心跳间隔(秒)")
    parser.add_argument("--restart-at", type=float, default=0.0, help="stale-1 重启时刻")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--csv", action="store_true", help="输出 CSV")
    args = parser.parse_args()

    scenario = build_scenario(
        n_tasks=args.tasks,
        arrival_gap=args.gap,
        ttl=args.ttl,
        heartbeat_interval=args.heartbeat,
        restart_at=args.restart_at,
    )
    _scenario, runs, details = run_both(scenario)

    if args.json:
        print(json.dumps([r.as_row() for r in runs], ensure_ascii=False, indent=2))
        return
    if args.csv:
        buf = io.StringIO()
        rows = [r.as_row() for r in runs]
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        print(buf.getvalue().rstrip())
        return

    print("场景：1 个全段预热的忙碌热节点 + 2 个空闲冷节点 + 1 个重启(STALE)节点")
    print(
        f"作业数={len(scenario.tasks)}，到达间隔={args.gap}s，"
        f"TTL={args.ttl}s，心跳={args.heartbeat}s，"
        f"贵段拉取={scenario.segments['x1'].pull_seconds}s，"
        f"便宜段拉取={scenario.segments['s1'].pull_seconds}s"
    )
    print()
    print(compare_runs(runs))
    print()

    # 每节点作业分派明细：直观呈现热节点堆积与冷节点分流
    for name in ("proximity", "wait-aware"):
        detail = details[name]
        recs = {
            tid: r for tid, r in detail["records"].items()
            if tid != "blocker"
        }
        per_node: dict[str, list[int]] = {}
        for r in recs.values():
            key = r.node_id or "(未分派)"
            started = 1 if r.started_at is not None else 0
            per_node.setdefault(key, [0, 0])
            per_node[key][0] += 1
            per_node[key][1] += started
        summary = "，".join(
            f"{node} 分派{cnt}个/启动{st}个"
            for node, (cnt, st) in sorted(per_node.items())
        )
        print(f"[{name}] 节点分派：{summary}")
    print()

    prox, wait = runs
    print("结论：")
    if not prox.liveness_ok:
        print(
            f"- 纯邻近性：{prox.tasks_unassigned}/{prox.tasks_total} 个作业窗口内从未启动，"
            f"全部堆积在热节点（峰值队列 {prox.max_queue_depth} 深），"
            "只看数据局部性导致可观测的饿死。"
        )
    print(
        f"- 带等待预估：{wait.tasks_started}/{wait.tasks_total} 启动、"
        f"{wait.tasks_completed} 个完成，最大排队等待 {wait.max_queue_wait:.1f}s，"
        f"冷节点分担负载（峰值队列 {wait.max_queue_depth} 深），无无限推迟。"
    )
    if wait.overturned_stale or wait.restart_misses:
        print(
            f"- 反馈闭环：启动端发现 {wait.restart_misses} 个重启丢失段、"
            f"{wait.stale_misses} 个 STALE 失效段，目录已据观察修正，"
            f"STALE 声明被推翻 {wait.overturned_stale} 次。"
        )
    pull_delta = wait.total_pull_seconds - prox.total_pull_seconds
    print(
        f"- 代价权衡：等待预估策略多花 {pull_delta:.1f}s 拉取（冷节点重拉贵段），"
        f"换得 {wait.tasks_completed} 个作业在窗口内完成"
        f"（纯邻近性完成 {prox.tasks_completed} 个）；"
        f"预热段保留成本两者同为 {prox.retention_prewarmed:.2f}，"
        f"等待预估额外的 {wait.retention_pulled:.2f} 是冷节点重拉段的临时占用。"
    )


if __name__ == "__main__":
    main()
