import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dqn_agent import DQNAgent, LearnStats, ReplayBuffer


class DQNAgentTests(unittest.TestCase):
    def test_replay_buffer_wraps_and_samples(self):
        buffer = ReplayBuffer(capacity=3, state_dim=4, seed=7)
        state = np.zeros(4, dtype=np.float32)
        for index in range(5):
            buffer.add(state + index, index % 2, float(index), state + index + 1, False)
        self.assertEqual(len(buffer), 3)
        batch = buffer.sample(2)
        self.assertEqual(batch[0].shape, (2, 4))
        self.assertEqual(batch[1].dtype, np.int64)

    def test_replay_buffer_preserves_next_action_masks(self):
        buffer = ReplayBuffer(capacity=4, state_dim=2, seed=8, action_dim=3)
        state = np.zeros(2, dtype=np.float32)
        mask = np.array([True, False, True])
        buffer.add(state, 0, 1.0, state, False, next_action_mask=mask)
        batch = buffer.sample(1)
        self.assertEqual(len(batch), 6)
        np.testing.assert_array_equal(batch[5][0], mask)
        with self.assertRaisesRegex(ValueError, "next action mask size"):
            buffer.add(state, 0, 1.0, state, False, next_action_mask=np.array([True]))

    def test_masked_action_and_learning(self):
        config = {
            "hidden_sizes": [32, 32],
            "batch_size": 4,
            "warmup_steps": 4,
            "replay_capacity": 32,
            "target_update_steps": 2,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        }
        agent = DQNAgent(6, 3, config, seed=3)
        state = np.zeros(6, dtype=np.float32)
        self.assertIn(agent.select_action(state, epsilon=0.0, action_mask=np.array([False, True, False])), [1])
        for index in range(8):
            agent.remember(state + index, index % 3, 1.0, state + index + 1, index == 7)
            stats = agent.learn()
        self.assertIsInstance(stats, LearnStats)
        self.assertTrue(np.isfinite(stats.loss))
        self.assertGreater(agent.learning_steps, 0)

    def test_reward_scaling_and_soft_target_update(self):
        config = {
            "hidden_sizes": [8],
            "batch_size": 1,
            "warmup_steps": 1,
            "reward_scale": 0.1,
            "target_tau": 0.5,
            "learning_rate": 1e-2,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        }
        agent = DQNAgent(2, 2, config, seed=5)
        state = np.array([0.25, 0.75], dtype=np.float32)
        target_before = [parameter.detach().clone() for parameter in agent.target_network.parameters()]
        agent.remember(state, 0, -10.0, state, True)
        self.assertAlmostEqual(float(agent.replay_buffer.rewards[0]), -1.0, places=6)
        stats = agent.learn()
        self.assertIsInstance(stats, LearnStats)

        online_after = list(agent.q_network.parameters())
        target_after = list(agent.target_network.parameters())
        for before, online, target in zip(target_before, online_after, target_after):
            expected = torch.lerp(before, online.detach(), 0.5)
            self.assertTrue(torch.allclose(target, expected, atol=1e-7))

    def test_hard_target_update_remains_available(self):
        config = {
            "hidden_sizes": [8],
            "batch_size": 1,
            "warmup_steps": 1,
            "target_tau": 0.0,
            "target_update_steps": 2,
            "learning_rate": 1e-2,
            "torch_threads": 1,
            "torch_interop_threads": 1,
        }
        agent = DQNAgent(2, 2, config, seed=6)
        state = np.ones(2, dtype=np.float32)
        agent.remember(state, 0, 1.0, state, False)
        agent.learn()
        self.assertFalse(
            all(
                torch.allclose(online, target)
                for online, target in zip(agent.q_network.parameters(), agent.target_network.parameters())
            )
        )
        agent.learn()
        self.assertTrue(
            all(
                torch.allclose(online, target)
                for online, target in zip(agent.q_network.parameters(), agent.target_network.parameters())
            )
        )

    def test_stability_config_is_validated(self):
        with self.assertRaisesRegex(ValueError, "reward_scale"):
            DQNAgent(2, 2, {"reward_scale": 0.0}, seed=1)
        with self.assertRaisesRegex(ValueError, "target_tau"):
            DQNAgent(2, 2, {"target_tau": 1.1}, seed=1)

    def test_save_load_preserves_q_values(self):
        config = {"hidden_sizes": [16, 16], "torch_threads": 1, "torch_interop_threads": 1}
        source = DQNAgent(5, 2, config, seed=10)
        state = np.ones(5, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            source.save(path)
            restored = DQNAgent(5, 2, config, seed=11)
            restored.load(path)
            with torch.no_grad():
                expected = source.q_network(torch.as_tensor(state).reshape(1, -1)).cpu()
                actual = restored.q_network(torch.as_tensor(state).reshape(1, -1)).cpu()
            self.assertTrue(torch.allclose(expected, actual))


if __name__ == "__main__":
    unittest.main()
