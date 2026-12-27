"""Re-evaluate the published DQN policies without training or writing files."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch

from baselines import AgentPolicy
from dqn_agent import DQNAgent
from experiment_utils import evaluate_policy
from network_environment import NetworkLoadBalancingEnv


BENCHMARK = Path(__file__).resolve().parent / "benchmark"
METRICS = (
    "avg_latency_ms", "deadline_miss_rate", "drop_rate",
    "mice_avg_latency_ms", "elephant_avg_latency_ms",
    "avg_controllable_queue_delay_ms",
)


def main() -> None:
    meta = json.loads((BENCHMARK / "run_metadata.json").read_text(encoding="utf-8"))
    config = meta["config"]
    with (BENCHMARK / "metrics_by_seed.csv").open(encoding="utf-8-sig", newline="") as f:
        expected = {int(r["seed"]): r for r in csv.DictReader(f) if r["policy"] == "DQN"}
    if set(expected) != set(meta["seeds"]):
        raise ValueError("DQN seed list differs between the metadata and the CSV.")

    env = NetworkLoadBalancingEnv(config)
    rows = []
    differences = []
    for seed in meta["seeds"]:
        print(f"Evaluating seed {seed} ({meta['eval_episodes']} episodes)...", flush=True)
        agent = DQNAgent(env.state_dim, env.action_dim, config["dqn"], seed=seed)
        path = BENCHMARK / "weights" / f"dqn_seed_{seed}.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["weights_sha256"][path.relative_to(BENCHMARK).as_posix()]:
            raise SystemExit(f"Weight file does not match the benchmark: {path.name}")
        agent.q_network.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        agent.q_network.eval()
        row = evaluate_policy(config, AgentPolicy(agent), episodes=meta["eval_episodes"], seed=seed)
        rows.append(row)
        print(f"  latency={row['avg_latency_ms']:.2f} ms  "
              f"miss={row['deadline_miss_rate']:.2%}  drop={row['drop_rate']:.2%}", flush=True)
        for key in METRICS:
            target = float(expected[seed][key])
            if not math.isclose(row[key], target, rel_tol=1e-6, abs_tol=1e-8):
                differences.append(f"seed {seed}, {key}: {row[key]} vs expected {target}")

    latency = [r["avg_latency_ms"] for r in rows]
    miss = mean(r["deadline_miss_rate"] for r in rows)
    print(f"DQN: {mean(latency):.2f} +/- {stdev(latency):.2f} ms  miss={miss:.2%}")
    if differences:
        raise SystemExit("Benchmark mismatch:\n" + "\n".join(differences))
    print(f"PASS: {len(METRICS)} metrics matched for each of {len(rows)} seeds.")


if __name__ == "__main__":
    main()
