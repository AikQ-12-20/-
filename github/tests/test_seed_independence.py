import hashlib
from pathlib import Path
import tempfile
import unittest

from experiment_utils import (
    SEED_SCHEME_VERSION,
    build_reproducibility_metadata,
    derive_episode_seed,
    evaluate_policy,
    seed_derivation_metadata,
    validate_root_seeds,
)
from run_experiment import _select_seeds, train_dqn


class _Policy:
    name = "SeedPolicy"

    def act(self, env, state=None):
        return 0


class _SeedRecordingEnv:
    action_dim = 1
    reset_seeds = []

    def __init__(self, config=None, seed=0):
        self.seed = int(seed)
        self.time_ms = 0.0

    def reset(self, seed=None):
        self.seed = int(seed)
        self.time_ms = 0.0
        self.__class__.reset_seeds.append(self.seed)
        return [0.0], {}

    def step(self, action):
        self.time_ms = 100.0
        info = {
            "flow": {
                "flow_type": "mice",
                "direction": "east_west",
                "deadline_ms": 100.0,
                "size_mb": 1.0,
            },
            "latency_ms": 10.0,
            "deadline_missed": False,
            "dropped": False,
            "routed": True,
        }
        return [1.0], -1.0, True, info

    @property
    def metrics(self):
        return {}


class SeedIndependenceTests(unittest.TestCase):
    def test_seedsequence_hierarchy_is_stable_unique_and_domain_separated(self):
        self.assertEqual(SEED_SCHEME_VERSION, "numpy-seedsequence-v1")
        self.assertEqual(
            derive_episode_seed(42, "training", 0),
            7993770517160411898,
        )
        training = [
            derive_episode_seed(root_seed, "training", episode)
            for root_seed in (42, 43, 44)
            for episode in range(1200)
        ]
        evaluation = [
            derive_episode_seed(root_seed, "evaluation", episode)
            for root_seed in (42, 43, 44)
            for episode in range(40)
        ]
        self.assertEqual(len(training), len(set(training)))
        self.assertEqual(len(evaluation), len(set(evaluation)))
        self.assertTrue(set(training).isdisjoint(evaluation))
        self.assertEqual(
            training,
            [
                derive_episode_seed(root_seed, "training", episode)
                for root_seed in (42, 43, 44)
                for episode in range(1200)
            ],
        )

    def test_evaluation_reuses_one_sequence_within_root_seed(self):
        expected = [derive_episode_seed(42, "evaluation", episode) for episode in range(3)]
        observed = []
        for _ in range(2):
            _SeedRecordingEnv.reset_seeds = []
            row = evaluate_policy(
                {},
                _Policy(),
                episodes=3,
                seed=42,
                env_cls=_SeedRecordingEnv,
            )
            self.assertEqual(row["seed"], 42)
            observed.append(list(_SeedRecordingEnv.reset_seeds))
        self.assertEqual(observed, [expected, expected])

    def test_training_history_records_derived_episode_seed(self):
        config = {
            "topology": "leaf_spine",
            "num_leaf": 2,
            "num_spine": 2,
            "hosts_per_leaf": 1,
            "num_candidate_paths": 2,
            "episode_length": 1,
            "initial_flows": 1,
            "flow_arrival_rate": 0.1,
            "dqn": {
                "hidden_sizes": [8],
                "batch_size": 2,
                "warmup_steps": 2,
                "replay_capacity": 8,
                "torch_threads": 1,
                "torch_interop_threads": 1,
            },
        }
        _, history = train_dqn(config, episodes=3, seed=42)
        self.assertEqual(
            [row["episode_seed"] for row in history],
            [derive_episode_seed(42, "training", episode) for episode in range(3)],
        )

    def test_duplicate_roots_and_invalid_seed_inputs_are_rejected(self):
        self.assertEqual(validate_root_seeds([42, 43, 44]), [42, 43, 44])
        with self.assertRaisesRegex(ValueError, "duplicate root seeds"):
            validate_root_seeds([42, 42])
        with self.assertRaisesRegex(ValueError, "duplicate root seeds"):
            _select_seeds([42, 42], {}, 42)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            derive_episode_seed(-1, "training", 0)
        with self.assertRaisesRegex(ValueError, "unknown seed stream"):
            derive_episode_seed(42, "unknown", 0)

    def test_reproducibility_metadata_records_runtime_scheme_and_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.py"
            content = b"print('seed metadata')\n"
            source.write_bytes(content)
            metadata = build_reproducibility_metadata({"source.py": source})
        self.assertEqual(metadata["seed_derivation"], seed_derivation_metadata())
        self.assertEqual(
            metadata["source_sha256"]["source.py"],
            hashlib.sha256(content).hexdigest(),
        )
        self.assertIn("python", metadata["runtime"])
        self.assertIn("numpy", metadata["runtime"]["packages"])


if __name__ == "__main__":
    unittest.main()
