"""指派策略：STALE 期望定价、纯邻近性的热节点堆积、等待预估的防饿死。"""

import unittest

from pointwise.directory import CacheDirectory
from pointwise.models import Presence, Segment, Task
from pointwise.node import NodeRuntime
from pointwise.scheduler import (
    Assignment,
    NodeView,
    ProximityPolicy,
    WaitAwarePolicy,
    expected_pull_seconds,
)


def _seg(seg_id: str, pull: float, retention: float = 0.0) -> Segment:
    return Segment(seg_id, 10.0, pull, retention_per_s=retention)


class TestExpectedPricing(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = {
            "cheap": _seg("cheap", 6.0),
            "pricey": _seg("pricey", 60.0),
        }
        self.task = Task("j", ("cheap", "pricey"), compute_seconds=10.0)

    def _view(self, node_id: str, free_at: float, depth: int, rate: float = 0.0):
        return NodeView(
            node_id=node_id, busy=depth > 0, projected_free_at=free_at,
            queue_depth=depth, capacity_mb=1000.0, used_mb=0.0,
            held_retention_rate=rate,
        )

    def test_present_is_free_missing_is_full_price(self) -> None:
        directory = CacheDirectory(ttl=10.0)
        directory.heartbeat("hot", ["cheap", "pricey"], at=0.0)
        entries = directory.view_for("hot", self.task.segment_ids, now=1.0)
        pull, savings, nominal = expected_pull_seconds(entries, self.segments, 1.0)
        self.assertEqual(pull, 0.0)
        self.assertEqual(savings, 66.0)
        self.assertEqual(nominal, 66.0)

        cold = directory.view_for("cold", self.task.segment_ids, now=1.0)
        pull, _sav, nominal = expected_pull_seconds(cold, self.segments, 1.0)
        self.assertEqual(pull, 66.0)

    def test_stale_priced_by_posterior_probability(self) -> None:
        directory = CacheDirectory(ttl=10.0)
        directory.heartbeat("n", ["cheap", "pricey"], at=0.0)
        directory.mark_node_restarted("n", at=1.0)
        # 无信息先验：期望拉取 = 0.5 × 全价
        entries = directory.view_for("n", self.task.segment_ids, now=2.0)
        pull, _sav, _nom = expected_pull_seconds(entries, self.segments, 1.0)
        self.assertAlmostEqual(pull, 33.0)

    def test_bandwidth_scales_pull(self) -> None:
        directory = CacheDirectory(ttl=10.0)
        entries = directory.view_for("cold", self.task.segment_ids, now=0.0)
        pull, _sav, _nom = expected_pull_seconds(entries, self.segments, 2.0)
        self.assertAlmostEqual(pull, 33.0)  # 两倍带宽


class TestPolicyChoice(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = {f"s{i}": _seg(f"s{i}", 10.0) for i in range(3)}
        self.segments["x"] = _seg("x", 100.0, retention=1.0)
        self.task = Task("j", tuple(self.segments), compute_seconds=10.0)

    def _views(self) -> list[NodeView]:
        # 热节点：全段 PRESENT，但排了长队，300s 后才空闲
        hot = NodeView("hot", busy=True, projected_free_at=300.0,
                       queue_depth=8, capacity_mb=1000.0, used_mb=100.0,
                       held_retention_rate=1.0)
        # 冷节点：空缓存、此刻空闲
        cold = NodeView("cold", busy=False, projected_free_at=0.0,
                        queue_depth=0, capacity_mb=1000.0, used_mb=0.0)
        return [hot, cold]

    def test_proximity_picks_busy_hot_node_ignoring_wait(self) -> None:
        directory = CacheDirectory(ttl=10.0)
        directory.heartbeat("hot", list(self.segments), at=0.0)
        policy = ProximityPolicy(tie_order=("hot", "cold"))
        assignment = policy.schedule(
            self.task, self._views(), directory, self.segments, now=0.0
        )
        self.assertIsNotNone(assignment)
        self.assertEqual(assignment.node_id, "hot")
        self.assertEqual(assignment.estimated_pull, 0.0)
        # 纯邻近性完全不看等待：预计完成时间仍暴露了热节点的排队
        self.assertGreater(assignment.expected_completion, 300.0)

    def test_wait_aware_picks_idle_cold_node(self) -> None:
        directory = CacheDirectory(ttl=10.0)
        directory.heartbeat("hot", list(self.segments), at=0.0)
        policy = WaitAwarePolicy(starvation_threshold=120.0)
        assignment = policy.schedule(
            self.task, self._views(), directory, self.segments, now=0.0
        )
        self.assertIsNotNone(assignment)
        self.assertEqual(assignment.node_id, "cold")
        # 冷节点：等待 0，但要全价拉取
        self.assertEqual(assignment.estimated_wait, 0.0)
        self.assertEqual(assignment.estimated_pull, 130.0)

    def test_starvation_override_guarantees_forward_progress(self) -> None:
        # 任务已经等了超过阈值：即使热节点邻近性满分，也只按完成时间选
        directory = CacheDirectory(ttl=10.0)
        directory.heartbeat("hot", list(self.segments), at=0.0)
        old_task = Task("old", tuple(self.segments),
                        compute_seconds=10.0, arrival=0.0)
        policy = WaitAwarePolicy(starvation_threshold=50.0)
        assignment = policy.schedule(
            old_task, self._views(), directory, self.segments, now=60.0
        )
        self.assertEqual(assignment.node_id, "cold")

    def test_queue_depth_cap_defers_instead_of_unbounded_piling(self) -> None:
        directory = CacheDirectory(ttl=10.0)
        directory.heartbeat("hot", list(self.segments), at=0.0)
        saturated = NodeView("hot", busy=True, projected_free_at=100.0,
                             queue_depth=32, capacity_mb=1000.0, used_mb=100.0)
        policy = ProximityPolicy(max_queue_depth=32)
        self.assertIsNone(
            policy.schedule(self.task, [saturated], directory,
                            self.segments, now=0.0)
        )


if __name__ == "__main__":
    unittest.main()
