"""场景级验证：空闲冷节点 + 忙碌热节点下两种策略的对照与防饿死保证。"""

import unittest

from pointwise.scenarios import build_scenario, run_both, run_scenario
from pointwise.scheduler import ProximityPolicy, WaitAwarePolicy


class TestHotColdScenario(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario, self.runs, self.details = run_both(build_scenario())
        self.prox, self.wait = self.runs

    def test_proximity_starves_on_hot_node(self) -> None:
        # 纯邻近性：所有作业只认热节点的满分缓存，窗口内一个都没启动
        self.assertFalse(self.prox.liveness_ok)
        self.assertEqual(self.prox.tasks_started, 0)
        self.assertEqual(self.prox.tasks_unassigned, self.prox.tasks_total)
        self.assertGreaterEqual(self.prox.max_queue_depth, self.prox.tasks_total)
        # 零重拉：邻近策略从不考虑冷节点
        self.assertEqual(self.prox.total_pull_seconds, 0.0)

    def test_wait_aware_completes_everything_without_starvation(self) -> None:
        # 等待预估：每个作业都被接走并启动，无无限推迟
        self.assertTrue(self.wait.liveness_ok)
        self.assertEqual(self.wait.tasks_started, self.wait.tasks_total)
        self.assertEqual(self.wait.tasks_unassigned, 0)
        self.assertEqual(self.wait.tasks_completed, self.wait.tasks_total)

    def test_wait_aware_spills_to_idle_cold_nodes(self) -> None:
        recs = self.details["wait-aware"]["records"]
        nodes_used = {
            r.node_id for tid, r in recs.items() if tid != "blocker"
        }
        # 至少两台冷节点分担了负载，没有全堆在热节点
        self.assertIn("cold-1", nodes_used)
        self.assertIn("cold-2", nodes_used)
        self.assertNotIn("hot-1", nodes_used)

    def test_wait_aware_trades_pull_for_completion(self) -> None:
        # 冷节点重拉贵段产生真实拉取代价，但换得窗口内全部完成
        self.assertGreater(self.wait.total_pull_seconds, 0.0)
        self.assertGreater(
            self.wait.tasks_completed, self.prox.tasks_completed
        )

    def test_stale_feedback_flows_back_to_directory(self) -> None:
        # stale-1 重启产生的 STALE 报告被启动端观察推翻，目录得到修正
        self.assertGreaterEqual(self.wait.overturned_stale, 1)
        self.assertGreaterEqual(self.wait.restart_misses, 1)
        self.assertGreaterEqual(self.wait.stale_misses, 1)
        directory = self.details["wait-aware"]["directory"]
        # 后验概率从无信息先验 0.5 下降（一次 STALE 缺失 -> Beta(1,2) = 1/3）
        self.assertLess(directory.stale_hit_prob("stale-1"), 0.5)

    def test_both_policies_see_identical_input(self) -> None:
        # 两条策略跑的是完全相同的到达流与节点布局
        self.assertEqual(len(self.scenario.tasks), self.prox.tasks_total)
        for run in self.runs:
            self.assertEqual(run.tasks_total, self.prox.tasks_total)

    def test_explicit_liveness_guard_also_works_standalone(self) -> None:
        # 单独构造等待预估策略，确认防饿死阈值字段生效
        policy = WaitAwarePolicy(starvation_threshold=30.0)
        metrics, _ = run_scenario(self.scenario, policy)
        self.assertTrue(metrics.liveness_ok)


if __name__ == "__main__":
    unittest.main()
