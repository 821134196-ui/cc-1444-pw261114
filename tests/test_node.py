"""节点运行时：LRU 驱逐、保留成本、重启与启动检查。"""

import unittest

from pointwise.models import ObservationKind, Presence, Segment, Task
from pointwise.node import NodeRuntime


def _seg(seg_id: str, size: float, pull: float, retention: float = 0.0) -> Segment:
    return Segment(seg_id, size, pull, retention_per_s=retention)


class TestNodeLRU(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = {
            "a": _seg("a", 100, 5.0),
            "b": _seg("b", 100, 5.0),
            "c": _seg("c", 100, 5.0),
        }
        # 容量 250：最多放两段，第三段触发 LRU 驱逐
        self.node = NodeRuntime("n1", capacity_mb=250.0, segments=self.segments)

    def test_capacity_evicts_lru(self) -> None:
        self.node.load_segment("a", 0.0)
        self.node.load_segment("b", 1.0)
        self.node.touch("a")  # a 变新鲜，b 成为最久未用
        evicted = self.node.load_segment("c", 2.0)
        self.assertEqual(evicted, ["b"])
        self.assertEqual(set(self.node.held_segments()), {"a", "c"})
        self.assertEqual(self.node.eviction_count, 1)
        self.assertEqual(self.node.bytes_evicted, 100.0)

    def test_reload_refreshes_order(self) -> None:
        self.node.load_segment("a", 0.0)
        self.node.load_segment("b", 1.0)
        self.node.load_segment("a", 2.0)  # 命中并刷新
        evicted = self.node.load_segment("c", 3.0)
        self.assertEqual(evicted, ["b"])

    def test_oversized_segment_rejected(self) -> None:
        big = _seg("big", 999.0, 1.0)
        self.node.segments["big"] = big
        with self.assertRaises(ValueError):
            self.node.load_segment("big", 0.0)


class TestNodeRetention(unittest.TestCase):
    def test_retention_accrues_by_time(self) -> None:
        segments = {"a": _seg("a", 10, 1.0, retention=2.0)}
        node = NodeRuntime("n1", 100.0, segments)
        node.load_segment("a", 0.0)
        node._settle(10.0)
        self.assertAlmostEqual(node.retention_cost, 20.0)  # 2.0/s × 10s
        node._settle(15.0)
        self.assertAlmostEqual(node.retention_cost, 30.0)

    def test_no_retention_after_eviction(self) -> None:
        segments = {
            "a": _seg("a", 100, 1.0, retention=1.0),
            "b": _seg("b", 100, 1.0, retention=1.0),
        }
        node = NodeRuntime("n1", 100.0, segments)
        node.load_segment("a", 0.0)
        node.load_segment("b", 5.0)  # 驱逐 a
        node._settle(15.0)
        # a 只保留 5s（成本 5），b 保留 10s（成本 10）
        self.assertAlmostEqual(node.retention_cost, 15.0)


class TestNodeRestartAndLaunch(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = {
            "a": _seg("a", 10, 1.0),
            "b": _seg("b", 10, 1.0),
        }
        self.node = NodeRuntime("n1", 100.0, self.segments)
        self.node.load_segment("a", 0.0)
        self.node.load_segment("b", 1.0)
        self.task = Task("j1", ("a", "b"), compute_seconds=2.0)

    def test_restart_clears_cache_and_launch_reports_restart_miss(self) -> None:
        lost = self.node.restart(at=3.0)
        self.assertEqual(set(lost), {"a", "b"})
        self.assertEqual(self.node.restart_count, 1)
        observations = self.node.launch_check(
            self.task, now=4.0,
            expected={"a": Presence.STALE, "b": Presence.STALE},
        )
        kinds = {o.seg_id: o.kind for o in observations}
        self.assertEqual(kinds["a"], ObservationKind.MISSING_RESTART)
        self.assertEqual(kinds["b"], ObservationKind.MISSING_RESTART)

    def test_eviction_miss_distinguished_from_restart(self) -> None:
        # 模拟驱逐路径：直接从缓存移除（不经过 restart）
        self.node.cache.pop("a")
        observations = self.node.launch_check(
            self.task, now=2.0,
            expected={"a": Presence.PRESENT, "b": Presence.PRESENT},
        )
        kinds = {o.seg_id: o.kind for o in observations}
        self.assertEqual(kinds["a"], ObservationKind.MISSING_EVICTED)
        self.assertEqual(kinds["b"], ObservationKind.HIT)

    def test_launch_hit_touches_lru(self) -> None:
        self.node.launch_check(
            self.task, now=2.0,
            expected={"a": Presence.PRESENT, "b": Presence.PRESENT},
        )
        self.assertEqual(list(self.node.cache.keys())[-1], "b")  # b 最后被 touch


if __name__ == "__main__":
    unittest.main()
