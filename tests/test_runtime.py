"""端到端仿真：反馈闭环、重启 STALE、拉取串行与节点空闲接棒。"""

import unittest

from pointwise.directory import CacheDirectory
from pointwise.models import ObservationKind, Presence, Segment, Task
from pointwise.node import NodeRuntime
from pointwise.runtime import Simulation
from pointwise.scheduler import WaitAwarePolicy


def _seg(seg_id: str, pull: float, size: float = 10.0) -> Segment:
    return Segment(seg_id, size, pull, retention_per_s=0.01)


class TestSimulationFeedbackLoop(unittest.TestCase):
    def test_stale_restart_feeds_back_and_directory_corrects(self) -> None:
        segments = {"a": _seg("a", 5.0), "x": _seg("x", 50.0)}
        directory = CacheDirectory(ttl=8.0)

        stale = NodeRuntime("stale-1", 1000.0, segments)
        stale.load_segment("x", 0.0)
        cold = NodeRuntime("cold-1", 1000.0, segments)
        # 先让目录收到预热心跳，再关闭仿真器的初始心跳，避免它覆盖重启效果
        directory.heartbeat("stale-1", ["x"], at=0.0)
        directory.heartbeat("cold-1", [], at=0.0)
        policy = WaitAwarePolicy(starvation_threshold=120.0)
        sim = Simulation(directory, [stale, cold], policy, segments,
                         heartbeat_interval=4.0, initial_heartbeat=False)
        # t=2 启动：重启已发生、下一次心跳(t=4)未到，目录仍是 STALE
        task = Task("j1", ("a", "x"), compute_seconds=10.0, arrival=2.0)
        sim.submit(task)
        sim.schedule_restart("stale-1", at=1.0)  # 心跳后重启，目录条目老化
        records = sim.run()

        record = records["j1"]
        # 启动端确实发现 x 已随重启消失，且推翻的是 STALE 声明
        self.assertEqual(record.restart_misses, ["x"])
        self.assertEqual(record.stale_misses, ["x"])
        self.assertEqual(record.hits, [])
        # 目录收到反馈：STALE 声明被推翻，后验命中概率从 0.5 降到 1/3
        self.assertEqual(directory.overturned_stale, 1)
        self.assertAlmostEqual(directory.stale_hit_prob("stale-1"), 1 / 3)
        # 反馈当时条目被修正为 MISSING；任务随后重新拉取 x 并由心跳刷新为 PRESENT
        self.assertIn("x", record.pulls)
        self.assertIs(
            directory.lookup(record.node_id, "x", sim.now).presence,
            Presence.PRESENT,
        )
        # 任务仍然完成，没有被丢弃
        self.assertIsNotNone(record.completed_at)
        self.assertGreaterEqual(record.pull_seconds, 55.0)  # a(5) + x(50)

    def test_present_eviction_observed_on_launch(self) -> None:
        segments = {"a": _seg("a", 1.0, size=300.0),
                    "b": _seg("b", 1.0, size=300.0),
                    "c": _seg("c", 1.0, size=300.0)}
        directory = CacheDirectory(ttl=100.0)  # 长 TTL：目录始终声称 PRESENT
        node = NodeRuntime("n1", capacity_mb=600.0, segments=segments)
        node.load_segment("a", 0.0)
        node.load_segment("b", 1.0)
        node.load_segment("c", 2.0)  # 容量不足，a 被 LRU 驱逐
        # 驱逐发生在心跳之后：目录仍保留 a 的 PRESENT 声明
        directory.heartbeat("n1", ["a", "b"], at=0.5)
        sim = Simulation(directory, [node], WaitAwarePolicy(), segments,
                         initial_heartbeat=False)
        sim.submit(Task("j1", ("a", "b"), compute_seconds=2.0, arrival=3.0))
        records = sim.run()
        record = records["j1"]
        self.assertEqual(record.present_misses, ["a"])
        self.assertEqual(record.hits, ["b"])
        self.assertEqual(directory.overturned_present, 1)

    def test_serial_pulls_and_idle_handoff(self) -> None:
        segments = {f"s{i}": _seg(f"s{i}", 4.0) for i in range(3)}
        directory = CacheDirectory(ttl=10.0)
        n1 = NodeRuntime("n1", 1000.0, segments)
        n2 = NodeRuntime("n2", 1000.0, segments)
        sim = Simulation(directory, [n1, n2], WaitAwarePolicy(), segments)
        sim.submit(Task("j1", ("s0", "s1", "s2"), 5.0, arrival=0.0))
        sim.submit(Task("j2", ("s0",), 5.0, arrival=1.0))
        records = sim.run()
        # 两个任务被分散到两台空闲节点，而不是排队
        self.assertNotEqual(records["j1"].node_id, records["j2"].node_id)
        # j1：单节点上三段串行拉取 12s + 计算 5s = 17s
        self.assertAlmostEqual(records["j1"].completion_time, 17.0, places=6)
        # j2：t=1 到达，在另一节点 4s 拉取 + 5s 计算，相对到达 9s 完成
        self.assertAlmostEqual(records["j2"].completion_time, 9.0, places=6)
        # j1 拉完的段通过心跳进入目录，同节点的后续作业可命中
        directory.heartbeat(records["j1"].node_id, ["s0", "s1", "s2"], at=20.0)
        self.assertEqual(
            directory.held_segments(records["j1"].node_id, 20.0),
            {"s0", "s1", "s2"},
        )


class TestLivenessGuarantee(unittest.TestCase):
    def test_no_starvation_with_idle_cold_nodes(self) -> None:
        # 压力构造：热节点邻近性满分但极慢，冷节点空闲；任务数远超热节点吞吐
        segments = {f"s{i}": _seg(f"s{i}", 8.0) for i in range(4)}
        segments["x"] = _seg("x", 80.0)
        all_ids = tuple(segments)
        directory = CacheDirectory(ttl=1000.0)
        hot = NodeRuntime("hot", 10000.0, segments)
        for seg_id in all_ids:
            hot.load_segment(seg_id, 0.0)
        cold = NodeRuntime("cold", 10000.0, segments)
        policy = WaitAwarePolicy(
            starvation_threshold=30.0, max_queue_depth=32
        )
        sim = Simulation(directory, [hot, cold], policy, segments)
        # 预置一个超长任务占住热节点，使其在整个仿真窗口内都不可用
        sim.submit(Task("j00", all_ids, compute_seconds=10000.0, arrival=0.0))
        for i in range(1, 15):
            sim.submit(Task(f"j{i:02d}", all_ids, compute_seconds=10.0,
                            arrival=i * 2.0))
        records = sim.run()
        self.assertEqual(len(records), 15)
        self.assertTrue(all(r.completed_at is not None for r in records.values()))
        max_wait = max(r.queue_wait for r in records.values())
        # 冷节点每 2s 接一个作业、串行处理，排队等待有明确上界
        self.assertLess(max_wait, 300.0)
        # 除预置长任务外，其余作业全部由空闲冷节点接走——没有无限推迟
        cold_assignments = sum(
            1 for r in records.values() if r.node_id == "cold"
        )
        self.assertEqual(cold_assignments, 14)


if __name__ == "__main__":
    unittest.main()
