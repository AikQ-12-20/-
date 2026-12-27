"""Run reproducible non-learning routing baselines.

Examples
--------
``python run_baselines.py --quick``
    Three short episodes for a smoke test.

``python run_baselines.py --config config.json --episodes 40 --seeds 42 43 44``
    Multi-seed benchmark suitable for the thesis tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence

from baselines import POLICY_ORDER, default_baselines
from experiment_utils import (
    aggregate_metrics,
    build_reproducibility_metadata,
    evaluate_policy,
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


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a JSON object: {path}")
    return dict(value)


def _policy_filter(policies: Sequence[Any], requested: str | None) -> List[Any]:
    if not requested:
        return list(policies)
    names = {item.strip().lower() for item in requested.split(",") if item.strip()}
    selected = [policy for policy in policies if str(policy.name).lower() in names]
    if not selected:
        known = ", ".join(str(policy.name) for policy in policies)
        raise ValueError(f"no requested policy matched; available: {known}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark routing baselines in the data-center simulator")
    parser.add_argument("--config", type=Path, default=Path("config.json"), help="JSON simulator configuration")
    parser.add_argument("--episodes", type=int, default=None, help="evaluation episodes per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="random seeds")
    parser.add_argument("--output-dir", type=Path, default=None, help="result directory")
    parser.add_argument("--policies", default=None, help="comma-separated policy names")
    parser.add_argument("--trace", action="store_true", help="write a first-seed action trace JSON")
    parser.add_argument("--quick", action="store_true", help="short deterministic smoke run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent
    source_files = {
        "run_baselines.py": project_root / "run_baselines.py",
        "experiment_utils.py": project_root / "experiment_utils.py",
        "network_environment.py": project_root / "network_environment.py",
        "baselines.py": project_root / "baselines.py",
    }
    if args.config.is_file():
        source_files["config"] = args.config.resolve()
    reproducibility = build_reproducibility_metadata(source_files)
    base_seed = int(config.get("seed", 42))
    configured_seeds = args.seeds if args.seeds is not None else config.get(
        "experiment_seeds", [base_seed]
    )
    if isinstance(configured_seeds, (int, float)):
        configured_seeds = [configured_seeds]
    seeds = validate_root_seeds(configured_seeds or [base_seed])
    if args.quick:
        # Keep the quick run independent of a potentially long thesis config.
        config["episode_length"] = min(int(config.get("episode_length", 120)), 24)
        episodes = 3
        seeds = [seeds[0]]
    else:
        episodes = max(1, int(args.episodes if args.episodes is not None else config.get("eval_episodes", 20)))
    output_dir = args.output_dir or Path("results_baselines_quick" if args.quick else "results_baselines")
    output_dir.mkdir(parents=True, exist_ok=True)

    policies = _policy_filter(default_baselines(), args.policies)
    print("=== 数据中心网络路由基线实验 ===")
    print(f"seeds={seeds}, episodes_per_seed={episodes}, episode_length={config.get('episode_length', 120)}")
    print("policies=" + ", ".join(policy.name for policy in policies))

    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        set_global_seed(seed)
        for policy_index, policy in enumerate(policies):
            trace_path = None
            if args.trace and seed == seeds[0] and policy_index == 0:
                trace_path = output_dir / "trace.json"
            rows.append(
                evaluate_policy(
                    config,
                    policy,
                    episodes=episodes,
                    seed=int(seed),
                    trace_path=trace_path,
                )
            )

    summary = sort_summary(aggregate_metrics(rows), order=POLICY_ORDER)
    write_csv(rows, output_dir / "metrics_by_seed.csv")
    write_csv(summary, output_dir / "summary.csv")
    plot_comparison(summary, output_dir / "comparison.png")
    plot_traffic_class_comparison(summary, output_dir / "traffic_class_comparison.png")
    plot_action_distribution(summary, output_dir / "action_distribution.png")
    plot_topology(config, output_dir / "topology.png")
    write_json(
        {
            "config": config,
            "seeds": [int(seed) for seed in seeds],
            "episodes_per_seed": episodes,
            "policies": [policy.name for policy in policies],
            "invocation": [sys.executable, *sys.argv],
            **reproducibility,
            "output_files": [
                "metrics_by_seed.csv",
                "summary.csv",
                "comparison.png",
                "traffic_class_comparison.png",
                "action_distribution.png",
                "topology.png",
                "trace.json" if args.trace else None,
            ],
        },
        output_dir / "run_metadata.json",
    )

    print("\n=== 汇总（均值 +/- 标准差） ===")
    for row in summary:
        print(
            f"{row['policy']:20s} | "
            f"latency={row.get('avg_latency_ms_mean', 0.0):8.2f} +/- {row.get('avg_latency_ms_std', 0.0):6.2f} ms | "
            f"miss={row.get('deadline_miss_rate_mean', 0.0):.3f} | "
            f"drop={row.get('drop_rate_mean', 0.0):.3f} | "
            f"reward={row.get('avg_reward_per_step_mean', 0.0):8.4f}"
        )
    print(f"\n结果已保存到：{output_dir.resolve()}")


if __name__ == "__main__":
    main()
