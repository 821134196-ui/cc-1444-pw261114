"""缓存目录：TTL 软状态、心跳对账与观察反馈闭环。"""

import unittest

from pointwise.directory import CacheDirectory
from pointwise.models import Observation, ObservationKind, Presence


class TestDirectoryTTL(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = CacheDirectory(ttl=10.0)

    def test_present_then_stale_then_renewed(self) -> None:
        self.dir.heartbeat("n1", ["a", "b"], at=0.0)
        self.assertIs(
            self.dir.lookup("n1", "a", now=5.0).presence, Presence.PRESENT
        )
        # TTL 边界
        self.assertIs(
            self.dir.lookup("n1", "a", now=10.0).presence, Presence.PRESENT
        )
        # 报告在容器启动之前过期：降级为 STALE 而不是删除
        view = self.dir.lookup("n1", "a", now=11.0)
        self.assertIs(view.presence, Presence.STALE)
        self.assertAlmostEqual(view.stale_hit_prob, 0.5)  # Beta(1,1) 先验

        # 新心跳续期
        self.dir.heartbeat("n1", ["a", "b"], at=12.0)
        self.assertIs(
            self.dir.lookup("n1", "a", now=12.0).presence, Presence.PRESENT
        )

    def test_unknown_entry_is_missing_with_zero_prob(self) -> None:
        view = self.dir.lookup("n9", "ghost", now=1.0)
        self.assertIs(view.presence, Presence.MISSING)
        self.assertEqual(view.stale_hit_prob, 0.0)

    def test_heartbeat_eviction_marks_missing(self) -> None:
        self.dir.heartbeat("n1", ["a", "b"], at=0.0)
        # 节点 LRU 驱逐了 b：心跳集合不再包含它
        self.dir.heartbeat("n1", ["a"], at=2.0)
        self.assertIs(
            self.dir.lookup("n1", "b", now=2.0).presence, Presence.MISSING
        )
        # 重新装入后心跳可解除缺失确认
        self.dir.heartbeat("n1", ["a", "b"], at=4.0)
        self.assertIs(
            self.dir.lookup("n1", "b", now=4.0).presence, Presence.PRESENT
        )

    def test_restart_ages_entries_to_stale(self) -> None:
        self.dir.heartbeat("n1", ["a"], at=0.0)
        self.dir.mark_node_restarted("n1", at=1.0)
        self.assertIs(
            self.dir.lookup("n1", "a", now=1.0).presence, Presence.STALE
        )


class TestDirectoryFeedback(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = CacheDirectory(ttl=10.0)
        self.dir.heartbeat("n1", ["a", "b"], at=0.0)

    def test_stale_hit_updates_posterior(self) -> None:
        self.dir.mark_node_restarted("n1", at=1.0)
        # 第一次 STALE 下实际命中
        self.dir.apply_observation(
            Observation("n1", "a", ObservationKind.HIT, at=2.0,
                        expected=Presence.STALE)
        )
        # Beta(2,1) -> 2/3
        self.assertAlmostEqual(self.dir.stale_hit_prob("n1"), 2 / 3)
        view = self.dir.lookup("n1", "a", now=2.0)
        self.assertIs(view.presence, Presence.PRESENT)  # 命中刷新了条目

    def test_stale_miss_overturns_and_reduces_prob(self) -> None:
        self.dir.mark_node_restarted("n1", at=1.0)
        self.dir.apply_observation(
            Observation("n1", "a", ObservationKind.MISSING_RESTART, at=2.0,
                        expected=Presence.STALE)
        )
        # Beta(1,2) -> 1/3，且条目被修正为事实 MISSING
        self.assertAlmostEqual(self.dir.stale_hit_prob("n1"), 1 / 3)
        self.assertIs(
            self.dir.lookup("n1", "a", now=2.0).presence, Presence.MISSING
        )
        self.assertEqual(self.dir.overturned_stale, 1)

    def test_present_claim_overturned_by_eviction(self) -> None:
        # 目录仍称 PRESENT，启动端却发现段已被驱逐
        self.dir.apply_observation(
            Observation("n1", "b", ObservationKind.MISSING_EVICTED, at=5.0,
                        expected=Presence.PRESENT)
        )
        self.assertEqual(self.dir.overturned_present, 1)
        self.assertIs(
            self.dir.lookup("n1", "b", now=5.0).presence, Presence.MISSING
        )
        # 后续指派不会再踩同一个坑
        self.dir.apply_observation(
            Observation("n1", "b", ObservationKind.CONFIRMED_MISSING, at=6.0,
                        expected=Presence.MISSING)
        )
        self.assertEqual(self.dir.overturned_present, 1)

    def test_feedback_on_unknown_entry_creates_missing(self) -> None:
        self.dir.apply_observation(
            Observation("n2", "z", ObservationKind.MISSING_EVICTED, at=1.0,
                        expected=Presence.MISSING)
        )
        self.assertIs(
            self.dir.lookup("n2", "z", now=1.0).presence, Presence.MISSING
        )


if __name__ == "__main__":
    unittest.main()
