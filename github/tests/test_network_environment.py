import json
from pathlib import Path
import unittest

import numpy as np

from baselines import LeastLoadedPolicy, RandomPolicy, ShortestPathPolicy
from network_environment import NetworkLoadBalancingEnv


ROOT = Path(__file__).resolve().parents[1]


class NetworkEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "config.json").open("r", encoding="utf-8") as file:
            cls.config = json.load(file)

    def test_fat_tree_topology_counts_and_state(self):
        env = NetworkLoadBalancingEnv({"topology": "fat_tree", "k": 4, "initial_flows": 1}, seed=7)
        state, info = env.reset(seed=7)
        # k=4 canonical fat-tree: 16 hosts, 8 edge, 8 aggregation, 4 core,
        # plus two explicit North-South gateways.
        self.assertEqual(len(env.host_nodes), 16)
        self.assertEqual(len(env.edge_nodes), 8)
        self.assertEqual(len(env.aggregation_nodes), 8)
        self.assertEqual(len(env.core_nodes), 4)
        self.assertEqual(len(env.nodes), 38)
        self.assertEqual(len(env.links), 56)
        self.assertEqual(state.shape, (env.state_dim,))
        self.assertTrue(np.isfinite(state).all())
        self.assertEqual(info["topology"], "fat_tree")

    def test_reset_is_reproducible(self):
        env_a = NetworkLoadBalancingEnv(self.config, seed=1)
        env_b = NetworkLoadBalancingEnv(self.config, seed=2)
        state_a, info_a = env_a.reset(seed=123)
        state_b, info_b = env_b.reset(seed=123)
        np.testing.assert_allclose(state_a, state_b)
        self.assertEqual(info_a["flow"], info_b["flow"])

    def test_action_metrics_and_step_have_finite_values(self):
        env = NetworkLoadBalancingEnv(
            {"topology": "fat_tree", "k": 4, "episode_length": 4, "initial_flows": 2},
            seed=5,
        )
        state, _ = env.reset(seed=5)
        for action in range(env.action_dim):
            env.reset(seed=5)
            metrics = env.estimate_action_metrics(action)
            self.assertIn("path", metrics)
            self.assertIn("bottleneck_capacity_mbps", metrics)
            self.assertTrue(np.isfinite(metrics["cost"]))
            next_state, reward, done, info = env.step(action)
            self.assertEqual(next_state.shape, state.shape)
            self.assertTrue(np.isfinite(next_state).all())
            self.assertTrue(np.isfinite(reward))
            self.assertIn("latency_ms", info)
            self.assertIn("max_link_utilization", info)
            self.assertFalse(done)

    def test_gateways_are_not_transit_for_east_west_paths(self):
        env = NetworkLoadBalancingEnv({"topology": "leaf_spine", "num_leaf": 3, "num_spine": 2, "hosts_per_leaf": 2}, seed=4)
        env.reset(seed=4)
        flow = env.enqueue_flow(env.host_nodes[0], env.host_nodes[-1], 1.0, "mice", "east_west")
        env.current_flow = flow
        env.current_task = flow
        paths = env.candidate_paths(flow)
        self.assertTrue(paths)
        self.assertTrue(all(not any(node in env.gateway_nodes for node in path[1:-1]) for path in paths))

    def test_elephant_flow_occupies_finite_link_queue(self):
        env = NetworkLoadBalancingEnv(
            {
                "topology": "leaf_spine",
                "num_leaf": 2,
                "num_spine": 2,
                "hosts_per_leaf": 1,
                "initial_flows": 1,
                "episode_length": 3,
                "flow_arrival_rate": 0.0,
                "host_leaf_bandwidth_mbps": 100.0,
                "leaf_spine_bandwidth_mbps": 100.0,
                "service_efficiency": 0.5,
            },
            seed=9,
        )
        env.reset(seed=9)
        flow = env.enqueue_flow(env.host_nodes[0], env.host_nodes[1], 100.0, "elephant", "east_west", deadline_ms=10000.0)
        env.current_flow = flow
        env.current_task = flow
        _, _, _, info = env.step(0)
        self.assertGreater(info["total_routed_mb"], 0.0)
        self.assertGreater(float(np.max(env.link_utilization)), 0.0)
        # A 100 MB flow cannot drain completely in one 100 ms slot over a
        # 100 Mbps link, demonstrating finite bandwidth and persistence.
        self.assertGreater(sum(link.queue_mb for link in env.links.values()), 0.0)

    def test_invalid_action_and_gymnasium_adapter(self):
        env = NetworkLoadBalancingEnv({"episode_length": 1}, seed=3)
        env.reset()
        with self.assertRaises(ValueError):
            env.step(env.action_dim)
        observation, reward, terminated, truncated, info = env.step_gymnasium(0)
        self.assertEqual(observation.shape, (env.state_dim,))
        self.assertTrue(np.isfinite(reward))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertIn("action_name", info)

    def test_action_indices_address_unique_physical_paths(self):
        env = NetworkLoadBalancingEnv(self.config, seed=21)
        env.reset(seed=21)
        env.flow_queue.clear()
        flow = env.enqueue_flow(
            "host_0_0_0", "host_3_1_1", 2.0, "mice", "east_west", 500.0
        )
        env.current_flow = flow
        env.current_task = flow
        env._invalidate_action_cache()
        paths = env.action_candidate_paths()
        self.assertEqual(len(paths), env.action_dim)
        self.assertEqual(len(set(paths)), len(paths))
        self.assertGreater(len(paths[-1]), len(paths[0]))
        self.assertTrue(np.asarray(env.get_action_mask(), dtype=bool).all())

    def test_common_access_queue_is_separated_from_routing_queue(self):
        env = NetworkLoadBalancingEnv(self.config, seed=22)
        env.reset(seed=22)
        env.flow_queue.clear()
        flow = env.enqueue_flow(
            "host_0_0_0", "host_2_1_1", 1.0, "mice", "east_west", 500.0
        )
        env.current_flow = flow
        env.current_task = flow
        paths = env.action_candidate_paths()
        link_sets = [set(env._path_link_ids(path)) for path in paths]
        common = set.intersection(*link_sets)
        self.assertTrue(common)
        env.links[sorted(common)[0]].queue_mb = 10.0
        env._invalidate_action_cache()
        metrics = env.action_metrics()
        self.assertTrue(all(item["shared_queue_delay_ms"] > 0.0 for item in metrics))
        self.assertTrue(all(item["controllable_queue_delay_ms"] == 0.0 for item in metrics))

    def test_shortest_is_static_and_random_policy_does_not_change_workload_rng(self):
        env = NetworkLoadBalancingEnv(self.config, seed=23)
        env.reset(seed=23)
        env.flow_queue.clear()
        flow = env.enqueue_flow(
            "host_0_0_0", "host_3_1_1", 0.1, "mice", "east_west", 500.0
        )
        env.current_flow = flow
        env.current_task = flow
        primary_links = set(env._path_link_ids(env.action_candidate_paths()[0]))
        alternative_links = set(env._path_link_ids(env.action_candidate_paths()[1]))
        hot_links = sorted(primary_links - alternative_links)
        self.assertTrue(hot_links)
        env.links[hot_links[0]].queue_mb = 25.0
        env._invalidate_action_cache()
        self.assertEqual(ShortestPathPolicy().act(env), 0)
        self.assertNotEqual(LeastLoadedPolicy().act(env), 0)

        env_a = NetworkLoadBalancingEnv(self.config, seed=24)
        env_b = NetworkLoadBalancingEnv(self.config, seed=24)
        env_a.reset(seed=24)
        env_b.reset(seed=24)
        RandomPolicy().act(env_a)
        flow_a = env_a._new_flow()
        flow_b = env_b._new_flow()
        self.assertEqual(flow_a, flow_b)


if __name__ == "__main__":
    unittest.main()
