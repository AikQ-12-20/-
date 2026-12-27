"""Train and benchmark a DQN traffic scheduler.

The default run is suitable for generating thesis figures.  Use ``--quick``
for a deterministic smoke test that finishes in a few seconds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from baselines import AgentPolicy, POLICY_ORDER, default_baselines
from dqn_agent import DQNAgent
from experiment_utils import (
    _normalise_step,
    aggregate_metrics,
    build_reproducibility_metadata,
    derive_episode_seed,
    evaluate_policy,
    moving_average,
    plot_action_distribution,
    plot_comparison,
    plot_traffic_class_comparison,
    plot_topology,
    set_global_seed,
    sort_summary,
    validate_root_seeds,
    write_csv,
    write_json,
)
from network_environment import NetworkLoadBalancingEnv


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a JSON object: {path}")
    return dict(value)


def _episode_step(result: Any) -> Tuple[Any, float, bool, Mapping[str, Any]]:
    """Normalise either the compact or Gymnasium environment API."""

    return _normalise_step(result)


def train_dqn(
    config: Mapping[str, Any],
    episodes: int,
    seed: int,
    history_path: Optional[Path] = None,
) -> Tuple[DQNAgent, List[Dict[str, Any]]]:
    """Train one DQN and return its learning curve records."""

    set_global_seed(seed)
    env = NetworkLoadBalancingEnv(config, seed=seed)
    dqn_config = dict(config.get("dqn", {}))
    agent = DQNAgent(env.state_dim, env.action_dim, dqn_config, seed=seed)
    history: List[Dict[str, Any]] = []
    total_episodes = max(1, int(episodes))
    # Keep long runs readable while making short smoke tests responsive.
    progress_interval = max(1, min(25, total_episodes // 20 or 1))
    print(f"[seed={seed}] 开始训练，共 {total_episodes} 回合", flush=True)

    for episode in range(total_episodes):
        episode_seed = derive_episode_seed(seed, "training", episode)
        state, _ = env.reset(seed=episode_seed)
        done = False
        rewards: List[float] = []
        losses: List[float] = []
        latencies: List[float] = []
        misses = 0
        drops = 0
        while not done:
            mask = env.get_action_mask()
            action = agent.select_action(state, epsilon=agent.epsilon(), action_mask=mask)
            next_state, reward, done, info = _episode_step(env.step(action))
            next_mask = None if done else env.get_action_mask()
            agent.remember(
                state,
                action,
                reward,
                next_state,
                done,
                next_action_mask=next_mask,
            )
            stats = agent.learn()
            if stats is not None:
                losses.append(stats.loss)
            rewards.append(float(reward))
            try:
                latencies.append(float(info.get("latency_ms", 0.0)))
            except (AttributeError, TypeError, ValueError):
                latencies.append(0.0)
            if bool(info.get("deadline_missed", False)):
                misses += 1
            if bool(info.get("dropped", False)):
                drops += 1
            state = next_state

        steps = max(1, len(rewards))
        record = {
            "episode": float(episode + 1),
            "seed": float(seed),
            "episode_seed": episode_seed,
            "reward": float(sum(rewards) / steps),
            "latency_ms": float(sum(latencies) / steps),
            "deadline_miss_rate": float(misses / steps),
            "drop_rate": float(drops / steps),
            "epsilon": float(agent.epsilon()),
            "loss": float(sum(losses) / max(1, len(losses))),
        }
        history.append(record)
        episode_number = episode + 1
        if episode_number == 1 or episode_number % progress_interval == 0 or episode_number == total_episodes:
            print(
                f"[seed={seed}] episode={episode_number}/{total_episodes} "
                f"reward={record['reward']:.4f} loss={record['loss']:.4f} "
                f"epsilon={record['epsilon']:.3f}",
                flush=True,
            )
            # Persist the partial curve during long runs so an interrupted
            # process does not discard every completed episode.
            if history_path is not None:
                write_csv(history, history_path)

    if history_path is not None:
        write_csv(history, history_path)
    print(f"[seed={seed}] 训练完成", flush=True)
    return agent, history


def plot_training_curve(history: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Plot per-episode multi-seed means without joining seed boundaries."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for training_curve.png") from exc

    rows = list(history)
    if not rows:
        raise ValueError("training history must not be empty")
    grouped: Dict[int, List[Mapping[str, Any]]] = {}
    by_seed: Dict[int, List[Mapping[str, Any]]] = {}
    for index, row in enumerate(rows):
        episode = int(float(row.get("episode", index + 1)))
        seed = int(float(row.get("seed", 0)))
        grouped.setdefault(episode, []).append(row)
        by_seed.setdefault(seed, []).append(row)
    episodes = sorted(grouped)

    def series(key: str) -> Tuple[np.ndarray, np.ndarray]:
        means: List[float] = []
        deviations: List[float] = []
        for episode in episodes:
            values = np.asarray(
                [float(row.get(key, 0.0)) for row in grouped[episode]], dtype=float
            )
            means.append(float(values.mean()))
            deviations.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        return np.asarray(means), np.asarray(deviations)

    reward, reward_std = series("reward")
    loss, _ = series("loss")
    miss, miss_std = series("deadline_miss_rate")
    window = max(1, min(30, len(episodes) // 12 or 1))
    reward_smooth = np.asarray(moving_average(reward, window), dtype=float)
    loss_smooth = np.asarray(moving_average(loss, window), dtype=float)
    miss_smooth = np.asarray(moving_average(miss, window), dtype=float)
    smooth_x = episodes[-len(reward_smooth) :]

    figure, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for seed, seed_rows in sorted(by_seed.items()):
        ordered = sorted(seed_rows, key=lambda row: float(row.get("episode", 0.0)))
        axes[0].plot(
            [float(row.get("episode", 0.0)) for row in ordered],
            [float(row.get("reward", 0.0)) for row in ordered],
            color="#9eb6cc",
            linewidth=0.55,
            alpha=0.20,
            label="单种子原始回报" if seed == sorted(by_seed)[0] else None,
        )
    axes[0].fill_between(
        episodes,
        reward - reward_std,
        reward + reward_std,
        color="#4f81bd",
        alpha=0.14,
        label="种子间标准差",
    )
    axes[0].plot(smooth_x, reward_smooth, color="#245b8f", linewidth=2.0, label="平均回报（滑动平均）")
    axes[0].set_ylabel("每步平均回报")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)
    axes[1].plot(episodes, loss, color="#edb27a", linewidth=0.8, alpha=0.60, label="平均 DQN 损失")
    axes[1].plot(smooth_x, loss_smooth, color="#c45a00", linewidth=1.8, label="损失（滑动平均）")
    axes[1].set_ylabel("Huber 损失")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    axes[2].fill_between(
        episodes,
        np.maximum(0.0, miss - miss_std),
        np.minimum(1.0, miss + miss_std),
        color="#58a88a",
        alpha=0.14,
    )
    axes[2].plot(smooth_x, miss_smooth, color="#147d64", linewidth=1.8, label="违约率（滑动平均）")
    axes[2].set_xlabel("训练回合")
    axes[2].set_ylabel("截止时间违约率")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False)
    figure.suptitle("DQN 训练过程")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _select_seeds(value: Optional[Sequence[int]], config: Mapping[str, Any], base_seed: int) -> List[int]:
    if value:
        seeds = [int(item) for item in value]
    else:
        configured = config.get("experiment_seeds", [base_seed])
        if isinstance(configured, (int, float)):
            configured = [configured]
        seeds = [int(item) for item in configured]
    return validate_root_seeds(seeds or [int(base_seed)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="数据中心网络 DQN 负载均衡实验")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--episodes", type=int, default=None, help="每个随机种子的训练回合数")
    parser.add_argument("--eval-episodes", type=int, default=None, help="每个策略的评估回合数")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="短实验，用于验收安装和接口")
    parser.add_argument("--skip-baselines", action="store_true", help="只评估 DQN")
    parser.add_argument("--trace", action="store_true", help="写入 DQN 首个评估回合的动作轨迹")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent
    source_files = {
        "run_experiment.py": project_root / "run_experiment.py",
        "experiment_utils.py": project_root / "experiment_utils.py",
        "network_environment.py": project_root / "network_environment.py",
        "dqn_agent.py": project_root / "dqn_agent.py",
        "baselines.py": project_root / "baselines.py",
        "config": args.config.resolve(),
    }
    reproducibility = build_reproducibility_metadata(source_files)
    base_seed = int(config.get("seed", 42))
    seeds = _select_seeds(args.seeds, config, base_seed)
    if args.quick:
        config["episode_length"] = min(int(config.get("episode_length", 160)), 24)
        train_episodes = 12 if args.episodes is None else max(1, int(args.episodes))
        eval_episodes = 3 if args.eval_episodes is None else max(1, int(args.eval_episodes))
        seeds = [seeds[0]]
        output_dir = args.output_dir or Path("results_quick")
    else:
        train_episodes = max(1, int(args.episodes if args.episodes is not None else config.get("train_episodes", 300)))
        eval_episodes = max(1, int(args.eval_episodes if args.eval_episodes is not None else config.get("eval_episodes", 20)))
        output_dir = args.output_dir or Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== 数据中心网络强化学习负载均衡实验 ===", flush=True)
    print(f"topology={config.get('topology', 'fat_tree')}, seeds={seeds}, train_episodes={train_episodes}, eval_episodes={eval_episodes}", flush=True)

    all_rows: List[Dict[str, Any]] = []
    all_history: List[Dict[str, Any]] = []
    for seed in seeds:
        model_path = output_dir / "models" / f"dqn_seed_{seed}.pt"
        history_path = output_dir / "models" / f"training_seed_{seed}.csv"
        agent, history = train_dqn(config, train_episodes, seed, history_path)
        agent.save(model_path)
        all_history.extend(history)

        policies = [] if args.skip_baselines else default_baselines()
        policies = [AgentPolicy(agent, name="DQN"), *policies]
        for policy_index, policy in enumerate(policies):
            print(
                f"[seed={seed}] 开始评估策略 {policy.name} "
                f"({policy_index + 1}/{len(policies)}), 共 {eval_episodes} 回合",
                flush=True,
            )
            trace_path = None
            if args.trace and seed == seeds[0] and policy_index == 0:
                trace_path = output_dir / "trace.json"

            def report_eval_progress(completed: int, total: int, *, policy_name: str = policy.name) -> None:
                print(
                    f"[seed={seed}] {policy_name} 评估回合 {completed}/{total}",
                    flush=True,
                )

            row = evaluate_policy(
                config,
                policy,
                episodes=eval_episodes,
                seed=seed,
                trace_path=trace_path,
                progress_interval=max(1, min(10, eval_episodes // 4 or 1)),
                progress_callback=report_eval_progress,
            )
            row["training_seed"] = int(seed)
            all_rows.append(row)
            print(
                f"[seed={seed}] 完成评估策略 {policy.name} "
                f"({policy_index + 1}/{len(policies)})",
                flush=True,
            )
        print(f"seed={seed}: model={model_path.name}", flush=True)

    summary = sort_summary(aggregate_metrics(all_rows), order=POLICY_ORDER)
    write_csv(all_rows, output_dir / "metrics_by_seed.csv")
    write_csv(summary, output_dir / "summary.csv")
    write_csv(all_history, output_dir / "training_history.csv")
    plot_comparison(summary, output_dir / "comparison.png")
    plot_traffic_class_comparison(summary, output_dir / "traffic_class_comparison.png")
    plot_action_distribution(summary, output_dir / "action_distribution.png")
    plot_topology(config, output_dir / "topology.png")
    plot_training_curve(all_history, output_dir / "training_curve.png")
    metadata = {
        "config": config,
        "seeds": seeds,
        "train_episodes": train_episodes,
        "eval_episodes": eval_episodes,
        "policies": [row.get("policy") for row in summary],
        "invocation": [sys.executable, *sys.argv],
        **reproducibility,
        "output_files": [
            "models/",
            "metrics_by_seed.csv",
            "summary.csv",
            "training_history.csv",
            "training_curve.png",
            "comparison.png",
            "traffic_class_comparison.png",
            "action_distribution.png",
            "topology.png",
            "trace.json" if args.trace else None,
        ],
    }
    write_json(metadata, output_dir / "run_metadata.json")

    print("\n=== 汇总（均值 +/- 标准差） ===", flush=True)
    for row in summary:
        print(
            f"{row['policy']:20s} | latency={row.get('avg_latency_ms_mean', 0.0):8.2f} +/- "
            f"{row.get('avg_latency_ms_std', 0.0):6.2f} ms | miss={row.get('deadline_miss_rate_mean', 0.0):.3f} | "
            f"drop={row.get('drop_rate_mean', 0.0):.3f} | reward={row.get('avg_reward_per_step_mean', 0.0):8.4f}",
            flush=True,
        )
    print(f"结果已保存到：{output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
