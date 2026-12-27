import unittest

from experiment_utils import evaluate_policy


class _Policy:
    name = "TestPolicy"

    def act(self, env, state=None):
        return 0


class _ClassifiedEnv:
    action_dim = 1
    episode_length = 4
    slot_ms = 100.0

    def __init__(self, config=None, seed=0):
        self.seed = seed
        self.time_ms = 0.0
        self.index = 0

    def reset(self, seed=None):
        self.index = 0
        self.time_ms = 0.0
        return [0.0], {}

    def step(self, action):
        records = [
            ("mice", "north_south", 10.0, False, False, 1.0),
            ("elephant", "east_west", 1000.0, True, False, 40.0),
            ("mice", "north_south", 30.0, False, False, 2.0),
            ("elephant", "east_west", 2000.0, True, True, 60.0),
        ]
        flow_type, direction, latency, missed, dropped, size = records[self.index]
        self.index += 1
        self.time_ms += self.slot_ms
        done = self.index == len(records)
        info = {
            "flow": {
                "flow_type": flow_type,
                "direction": direction,
                "deadline_ms": 100.0,
                "size_mb": size,
            },
            "flow_type": flow_type,
            "direction": direction,
            "latency_ms": latency,
            "deadline_missed": missed,
            "dropped": dropped,
            "routed": not dropped,
            "feasible": not dropped,
            "hops": 4,
            "controllable_queue_delay_ms": latency / 2.0,
        }
        return [float(self.index)], -latency, done, info

    @property
    def metrics(self):
        return {}


class ExperimentUtilsTests(unittest.TestCase):
    def test_evaluation_reports_traffic_class_percentiles_and_byte_drops(self):
        row = evaluate_policy({}, _Policy(), episodes=1, env_cls=_ClassifiedEnv)
        self.assertEqual(row["mice_steps"], 2)
        self.assertEqual(row["elephant_steps"], 2)
        self.assertAlmostEqual(row["mice_avg_latency_ms"], 20.0)
        self.assertAlmostEqual(row["mice_latency_p95_ms"], 29.0)
        self.assertAlmostEqual(row["elephant_avg_latency_ms"], 1500.0)
        self.assertAlmostEqual(row["elephant_deadline_miss_rate"], 1.0)
        self.assertAlmostEqual(row["elephant_drop_rate"], 0.5)
        self.assertAlmostEqual(row["byte_drop_rate"], 60.0 / 103.0)
        self.assertAlmostEqual(row["simulation_time_s"], 0.4)


if __name__ == "__main__":
    unittest.main()
