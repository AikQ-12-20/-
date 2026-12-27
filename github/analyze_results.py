"""Create thesis-ready tables from an experiment result directory."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


POLICY_LABELS = {
    "DQN": "DQN（本文）",
    "OracleGreedy": "单步代价贪心",
    "TrafficEngineered": "流量工程",
    "CapacityAware": "容量感知",
    "LeastLoaded": "最小负载",
    "ShortestPath": "最短路径",
    "ECMP": "ECMP",
    "FlowAware": "流感知启发式",
    "LatencyDeadline": "时延/截止时间启发式",
    "Random": "随机选路",
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return [dict(row) for row in csv.DictReader(file)]


def _number(row: Mapping[str, Any], key: str) -> float:
    try:
        value = float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _write_csv(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    rows = [dict(row) for row in rows]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _improvement(reference: float, candidate: float) -> float:
    """Positive means DQN is better for a lower-is-better metric."""

    return 100.0 * (reference - candidate) / abs(reference) if reference else 0.0


def build_report(results_dir: Path) -> tuple[Path, Path]:
    summary_path = results_dir / "summary.csv"
    history_path = results_dir / "training_history.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing result summary: {summary_path}")
    summary = _read_csv(summary_path)
    by_policy = {row.get("policy", ""): row for row in summary}
    if "DQN" not in by_policy:
        raise ValueError("summary.csv does not contain a DQN row")
    dqn = by_policy["DQN"]

    comparison_rows: List[Dict[str, Any]] = []
    for policy, row in by_policy.items():
        if policy == "DQN":
            continue
        comparison_rows.append(
            {
                "baseline": policy,
                "latency_improvement_pct": _improvement(
                    _number(row, "avg_latency_ms_mean"),
                    _number(dqn, "avg_latency_ms_mean"),
                ),
                "mice_latency_improvement_pct": _improvement(
                    _number(row, "mice_avg_latency_ms_mean"),
                    _number(dqn, "mice_avg_latency_ms_mean"),
                ),
                "mice_p95_improvement_pct": _improvement(
                    _number(row, "mice_latency_p95_ms_mean"),
                    _number(dqn, "mice_latency_p95_ms_mean"),
                ),
                "deadline_miss_improvement_pct": _improvement(
                    _number(row, "deadline_miss_rate_mean"),
                    _number(dqn, "deadline_miss_rate_mean"),
                ),
                "byte_drop_improvement_pct": _improvement(
                    _number(row, "byte_drop_rate_mean"),
                    _number(dqn, "byte_drop_rate_mean"),
                ),
            }
        )
    comparison_path = results_dir / "improvement_vs_baselines.csv"
    _write_csv(comparison_rows, comparison_path)

    lines = [
        "# 路由策略对比",
        "",
        "结果采用分层随机种子设计：同一根种子内各策略共享相同评估业务流，"
        "形成配对比较；不同根种子的业务流使用独立派生序列。数值为 "
        f"{int(_number(dqn, 'num_seeds'))} 个独立根种子的均值，括号内为根种子间样本标准差。",
        "",
        "## 策略对比",
        "",
        "| 策略 | 总体平均时延/ms | 老鼠流平均/ms | 老鼠流P95/ms | 大象流平均/ms | 违约率/% | 字节丢弃率/% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        policy = str(row.get("policy", ""))

        def mean_std(key: str, scale: float = 1.0) -> str:
            mean = scale * _number(row, f"{key}_mean")
            std = scale * _number(row, f"{key}_std")
            return f"{mean:.2f} ({std:.2f})"

        lines.append(
            "| "
            + " | ".join(
                [
                    POLICY_LABELS.get(policy, policy),
                    mean_std("avg_latency_ms"),
                    mean_std("mice_avg_latency_ms"),
                    mean_std("mice_latency_p95_ms"),
                    mean_std("elephant_avg_latency_ms"),
                    mean_std("deadline_miss_rate", 100.0),
                    mean_std("byte_drop_rate", 100.0),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## DQN 相对改进率",
            "",
            "正值表示 DQN 的对应指标更低。OracleGreedy 按当前决策的预测代价选路，不代表全局最优。",
            "",
            "| 对比策略 | 总体时延 | 老鼠流时延 | 老鼠流P95 | 违约率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in comparison_rows:
        policy = str(row["baseline"])
        lines.append(
            f"| {POLICY_LABELS.get(policy, policy)} | "
            f"{float(row['latency_improvement_pct']):.2f}% | "
            f"{float(row['mice_latency_improvement_pct']):.2f}% | "
            f"{float(row['mice_p95_improvement_pct']):.2f}% | "
            f"{float(row['deadline_miss_improvement_pct']):.2f}% |"
        )

    if history_path.exists():
        history = _read_csv(history_path)
        by_seed: Dict[str, List[Dict[str, str]]] = {}
        for row in history:
            by_seed.setdefault(str(row.get("seed", "0")), []).append(row)
        early_reward: List[float] = []
        late_reward: List[float] = []
        early_miss: List[float] = []
        late_miss: List[float] = []
        for seed_rows in by_seed.values():
            seed_rows.sort(key=lambda row: _number(row, "episode"))
            window = max(1, len(seed_rows) // 10)
            early_reward.append(sum(_number(row, "reward") for row in seed_rows[:window]) / window)
            late_reward.append(sum(_number(row, "reward") for row in seed_rows[-window:]) / window)
            early_miss.append(sum(_number(row, "deadline_miss_rate") for row in seed_rows[:window]) / window)
            late_miss.append(sum(_number(row, "deadline_miss_rate") for row in seed_rows[-window:]) / window)
        mean = lambda values: sum(values) / max(1, len(values))
        lines.extend(
            [
                "",
                "## 训练初期与末期对比",
                "",
                f"- 前 10% 回合平均回报：`{mean(early_reward):.4f}`",
                f"- 后 10% 回合平均回报：`{mean(late_reward):.4f}`",
                f"- 前 10% 回合平均违约率：`{100.0 * mean(early_miss):.2f}%`",
                f"- 后 10% 回合平均违约率：`{100.0 * mean(late_miss):.2f}%`",
            ]
        )

    report_path = results_dir / "thesis_results.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path, comparison_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成论文实验结果表")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    report, comparison = build_report(args.results_dir)
    print(f"论文结果摘要：{report.resolve()}")
    print(f"相对改进率：{comparison.resolve()}")


if __name__ == "__main__":
    main()
