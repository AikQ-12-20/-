"""Reusable evaluation, aggregation and plotting helpers.

The helpers intentionally depend on the small public environment protocol
(``reset``, ``step``, ``action_dim`` and ``metrics``) instead of a particular
RL implementation.  They can therefore be imported by both the baseline
benchmark and the DQN runner without duplicating metric bookkeeping.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, is_dataclass
import hashlib
from importlib import metadata as importlib_metadata
import json
import math
from pathlib import Path
import platform
import random
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # SimHei is available on the target Windows workstation and keeps the
    # Chinese thesis labels legible in generated PNGs.
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except ImportError:  # pragma: no cover - plotting is optional for smoke tests
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover - the environment has a stdlib fallback
    np = None  # type: ignore[assignment]


SEED_SCHEME_VERSION = "numpy-seedsequence-v1"
SEED_STREAM_IDS = {
    "training": 0,
    "validation": 1,
    "evaluation": 2,
}


def derive_episode_seed(root_seed: int, stream: str, episode_index: int) -> int:
    """Derive a reproducible, domain-separated uint64 episode seed."""

    if np is None:  # pragma: no cover - NumPy is a declared project dependency
        raise RuntimeError("NumPy is required for hierarchical seed derivation")
    root_seed = int(root_seed)
    episode_index = int(episode_index)
    if root_seed < 0:
        raise ValueError("root seed must be non-negative")
    if episode_index < 0:
        raise ValueError("episode index must be non-negative")
    try:
        stream_id = SEED_STREAM_IDS[str(stream)]
    except KeyError as exc:
        known = ", ".join(SEED_STREAM_IDS)
        raise ValueError(f"unknown seed stream {stream!r}; expected one of: {known}") from exc
    sequence = np.random.SeedSequence(
        entropy=root_seed,
        spawn_key=(stream_id, episode_index),
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def seed_derivation_metadata() -> Dict[str, Any]:
    """Describe the exact hierarchy needed to reproduce episode seeds."""

    return {
        "version": SEED_SCHEME_VERSION,
        "algorithm": "numpy.random.SeedSequence",
        "entropy": "root_seed",
        "spawn_key": ["stream_id", "zero_based_episode_index"],
        "output": "generate_state(1, dtype=uint64)[0]",
        "streams": dict(SEED_STREAM_IDS),
    }


def validate_root_seeds(seeds: Sequence[int]) -> List[int]:
    """Normalise root seeds and reject values that break independent repeats."""

    normalised = [int(seed) for seed in seeds]
    if not normalised:
        raise ValueError("at least one root seed is required")
    negative = [seed for seed in normalised if seed < 0]
    if negative:
        raise ValueError(f"root seeds must be non-negative: {negative}")
    seen = set()
    duplicates = []
    for seed in normalised:
        if seed in seen and seed not in duplicates:
            duplicates.append(seed)
        seen.add(seed)
    if duplicates:
        raise ValueError(f"duplicate root seeds are not allowed: {duplicates}")
    return normalised


def build_reproducibility_metadata(
    source_files: Mapping[str, str | Path],
) -> Dict[str, Any]:
    """Return seed, runtime and source-hash metadata for an experiment run."""

    packages: Dict[str, Optional[str]] = {}
    for package in ("numpy", "torch", "matplotlib"):
        try:
            packages[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            packages[package] = None
    source_sha256: Dict[str, str] = {}
    for label, source_path in source_files.items():
        path = Path(source_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"source file for metadata does not exist: {path}")
        source_sha256[str(label)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "seed_derivation": seed_derivation_metadata(),
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "platform": platform.platform(),
            "packages": packages,
        },
        "source_sha256": source_sha256,
    }


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch when they are installed."""

    random.seed(int(seed))
    if np is not None:
        np.random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
    except (ImportError, RuntimeError):
        pass


def _float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return a deterministic linear percentile without requiring NumPy."""

    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return 0.0
    position = min(1.0, max(0.0, float(percentile))) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _mapping_value(info: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """Read a metric from common nested info layouts."""

    if key in info:
        return info[key]
    for nested_key in ("metrics", "last_metrics", "current_action_preview"):
        nested = info.get(nested_key)
        if isinstance(nested, Mapping) and key in nested:
            return nested[key]
    return default


def _flow_value(info: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value = _mapping_value(info, key, None)
    if value is not None:
        return value
    flow = info.get("flow")
    if isinstance(flow, Mapping):
        return flow.get(key, default)
    return getattr(flow, key, default)


def _normalise_reset(result: Any) -> Tuple[Any, Mapping[str, Any]]:
    if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], Mapping):
        return result[0], result[1]
    return result, {}


def _normalise_step(result: Any) -> Tuple[Any, float, bool, Mapping[str, Any]]:
    if not isinstance(result, tuple):
        raise TypeError("environment.step must return a tuple")
    if len(result) == 4:
        state, reward, done, info = result
        return state, _float(reward), bool(done), info if isinstance(info, Mapping) else {}
    if len(result) >= 5:
        state, reward, terminated, truncated, info = result[:5]
        return (
            state,
            _float(reward),
            bool(terminated) or bool(truncated),
            info if isinstance(info, Mapping) else {},
        )
    raise TypeError("environment.step must return 4 or 5 values")


def _make_env(
    config: Mapping[str, Any] | str | Path,
    seed: int,
    env_cls: Optional[type] = None,
) -> Any:
    if env_cls is None:
        from network_environment import NetworkLoadBalancingEnv

        env_cls = NetworkLoadBalancingEnv
    try:
        env = env_cls(config, seed=int(seed))
    except TypeError:
        env = env_cls(config)
        if hasattr(env, "seed"):
            try:
                env.seed = int(seed)
            except (AttributeError, TypeError):
                pass
    return env


def _policy_name(policy: Any) -> str:
    return str(getattr(policy, "name", policy.__class__.__name__))


def _action_name(env: Any, action: int, info: Mapping[str, Any]) -> str:
    value = _mapping_value(info, "action_name", None)
    if value is not None:
        return str(value)
    names = getattr(env, "action_names", None)
    if names is not None and 0 <= action < len(names):
        return str(names[action])
    return f"action_{action}"


def evaluate_policy(
    config: Mapping[str, Any] | str | Path,
    policy: Any,
    episodes: int = 20,
    seed: int = 42,
    env_cls: Optional[type] = None,
    trace_path: Optional[str | Path] = None,
    progress_interval: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Evaluate one policy over deterministic episode seeds.

    A fresh environment is used for each seed so that a policy cannot inherit
    residual queues from a previous episode.  The returned row contains means
    over all decisions plus episode-level counters and action/traffic ratios.
    """

    episodes = max(1, int(episodes))
    progress_interval = max(1, int(progress_interval)) if progress_interval is not None else None
    policy_name = _policy_name(policy)
    totals: Dict[str, float] = defaultdict(float)
    action_counts: Dict[str, float] = defaultdict(float)
    flow_type_counts: Dict[str, float] = defaultdict(float)
    direction_counts: Dict[str, float] = defaultdict(float)
    grouped_totals: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    grouped_latencies: Dict[str, List[float]] = defaultdict(list)
    all_latencies: List[float] = []
    trace: List[Dict[str, Any]] = []
    total_steps = 0
    max_action_dim = 0
    episode_rows: List[Dict[str, Any]] = []

    for episode in range(episodes):
        episode_seed = derive_episode_seed(seed, "evaluation", episode)
        env = _make_env(config, episode_seed, env_cls)
        state, reset_info = _normalise_reset(env.reset(seed=episode_seed))
        done = False
        episode_step = 0
        episode_latency = 0.0
        episode_misses = 0.0
        while not done:
            action = int(policy.act(env, state))
            action_dim = int(getattr(env, "action_dim", getattr(env, "num_actions", action + 1)))
            max_action_dim = max(max_action_dim, action_dim)
            next_state, reward, done, info = _normalise_step(env.step(action))
            action_name = _action_name(env, action, info)
            metrics = info
            latency = _float(_mapping_value(metrics, "latency_ms", 0.0))
            deadline = _float(_flow_value(metrics, "deadline_ms", float("inf")), float("inf"))
            missed = _bool(_mapping_value(metrics, "deadline_missed", None), latency > deadline)
            dropped = _bool(_mapping_value(metrics, "dropped", None), False)
            routed = _mapping_value(metrics, "routed", None)
            if routed is None:
                routed = not dropped
            flow_type = str(_flow_value(metrics, "flow_type", "unknown")).lower()
            direction = str(_flow_value(metrics, "direction", "unknown")).lower().replace("-", "_")

            totals["reward"] += reward
            for key in (
                "latency_ms",
                "waiting_ms",
                "propagation_ms",
                "serialization_ms",
                "queue_delay_ms",
                "shared_queue_delay_ms",
                "controllable_queue_delay_ms",
                "controllable_serialization_ms",
                "routing_latency_ms",
                "cost",
                "hops",
                "core_hops",
                "bottleneck_capacity_mbps",
                "max_link_utilization",
                "mean_link_utilization",
                "controllable_max_link_utilization",
                "controllable_mean_link_utilization",
                "projected_fabric_imbalance",
                "size_mb",
            ):
                totals[key] += _float(_mapping_value(metrics, key, 0.0))
            totals["deadline_missed"] += float(missed)
            totals["dropped"] += float(dropped)
            totals["routed"] += float(_bool(routed, True))
            flow_size = _float(_flow_value(metrics, "size_mb", _mapping_value(metrics, "size_mb", 0.0)))
            if _bool(routed, True):
                totals["routed_size_mb"] += flow_size
            else:
                totals["dropped_size_mb"] += flow_size
            totals["queue_overflow"] += float(_bool(_mapping_value(metrics, "queue_overflow", False)))
            totals["feasible"] += float(_bool(_mapping_value(metrics, "feasible", not dropped), not dropped))
            action_counts[str(action)] += 1.0
            flow_type_counts[flow_type] += 1.0
            direction_counts[direction] += 1.0
            all_latencies.append(latency)
            groups = {flow_type, direction, f"{flow_type}_{direction}"}
            for group in groups:
                if group.startswith("unknown") or group.endswith("unknown"):
                    continue
                grouped = grouped_totals[group]
                grouped["steps"] += 1.0
                grouped["latency_ms"] += latency
                grouped["deadline_missed"] += float(missed)
                grouped["dropped"] += float(dropped)
                grouped["hops"] += _float(_mapping_value(metrics, "hops", 0.0))
                grouped[f"action_{action}"] += 1.0
                grouped["controllable_queue_delay_ms"] += _float(
                    _mapping_value(metrics, "controllable_queue_delay_ms", 0.0)
                )
                if _bool(routed, True):
                    grouped["routed_size_mb"] += flow_size
                else:
                    grouped["dropped_size_mb"] += flow_size
                grouped_latencies[group].append(latency)
            total_steps += 1
            episode_step += 1
            episode_latency += latency
            episode_misses += float(missed)
            if trace_path is not None:
                trace.append(
                    {
                        "episode": episode,
                        "step": episode_step,
                        "seed": episode_seed,
                        "action": action,
                        "action_name": action_name,
                        "reward": reward,
                        "flow_type": flow_type,
                        "direction": direction,
                        "latency_ms": latency,
                        "deadline_missed": missed,
                        "dropped": dropped,
                        "routed": bool(routed),
                        "hops": _float(_mapping_value(metrics, "hops", 0.0)),
                        "max_link_utilization": _float(_mapping_value(metrics, "max_link_utilization", 0.0)),
                        "controllable_queue_delay_ms": _float(
                            _mapping_value(metrics, "controllable_queue_delay_ms", 0.0)
                        ),
                        "shared_queue_delay_ms": _float(
                            _mapping_value(metrics, "shared_queue_delay_ms", 0.0)
                        ),
                        "routing_latency_ms": _float(
                            _mapping_value(metrics, "routing_latency_ms", 0.0)
                        ),
                        "controllable_max_link_utilization": _float(
                            _mapping_value(metrics, "controllable_max_link_utilization", 0.0)
                        ),
                    }
                )
            state = next_state
        env_metrics = getattr(env, "metrics", {})
        if callable(env_metrics):
            try:
                env_metrics = env_metrics()
            except TypeError:
                env_metrics = {}
        if isinstance(env_metrics, Mapping):
            for key in ("completed_flows", "dropped_flows", "total_routed_mb", "total_dropped_mb"):
                if key in env_metrics:
                    totals[f"env_{key}"] += _float(env_metrics[key])
        totals["simulation_time_ms"] += _float(getattr(env, "time_ms", 0.0))
        episode_rows.append(
            {
                "episode": episode,
                "steps": episode_step,
                "avg_latency_ms": episode_latency / max(episode_step, 1),
                "deadline_miss_rate": episode_misses / max(episode_step, 1),
            }
        )
        if progress_callback is not None:
            episode_number = episode + 1
            if (
                episode_number == 1
                or episode_number == episodes
                or (progress_interval is not None and episode_number % progress_interval == 0)
            ):
                progress_callback(episode_number, episodes)

    steps = max(total_steps, 1)
    row: Dict[str, Any] = {
        "seed": int(seed),
        "policy": policy_name,
        "episodes": episodes,
        "steps": int(total_steps),
        "avg_reward_per_step": totals["reward"] / steps,
        "avg_latency_ms": totals["latency_ms"] / steps,
        "avg_waiting_ms": totals["waiting_ms"] / steps,
        "avg_propagation_ms": totals["propagation_ms"] / steps,
        "avg_serialization_ms": totals["serialization_ms"] / steps,
        "avg_queue_delay_ms": totals["queue_delay_ms"] / steps,
        "avg_shared_queue_delay_ms": totals["shared_queue_delay_ms"] / steps,
        "avg_controllable_queue_delay_ms": totals["controllable_queue_delay_ms"] / steps,
        "avg_controllable_serialization_ms": totals["controllable_serialization_ms"] / steps,
        "avg_routing_latency_ms": totals["routing_latency_ms"] / steps,
        "avg_cost": totals["cost"] / steps,
        "avg_hops": totals["hops"] / steps,
        "avg_core_hops": totals["core_hops"] / steps,
        "avg_bottleneck_capacity_mbps": totals["bottleneck_capacity_mbps"] / steps,
        "avg_max_link_utilization": totals["max_link_utilization"] / steps,
        "avg_mean_link_utilization": totals["mean_link_utilization"] / steps,
        "avg_controllable_max_link_utilization": totals["controllable_max_link_utilization"] / steps,
        "avg_controllable_mean_link_utilization": totals["controllable_mean_link_utilization"] / steps,
        "avg_projected_fabric_imbalance": totals["projected_fabric_imbalance"] / steps,
        "avg_flow_size_mb": totals["size_mb"] / steps,
        "deadline_miss_rate": totals["deadline_missed"] / steps,
        "drop_rate": totals["dropped"] / steps,
        "route_success_rate": totals["routed"] / steps,
        "queue_overflow_rate": totals["queue_overflow"] / steps,
        "feasible_rate": totals["feasible"] / steps,
        "elephant_ratio": flow_type_counts["elephant"] / steps,
        "mice_ratio": flow_type_counts["mice"] / steps,
        "east_west_ratio": direction_counts["east_west"] / steps,
        "north_south_ratio": direction_counts["north_south"] / steps,
        "latency_p50_ms": _percentile(all_latencies, 0.50),
        "latency_p95_ms": _percentile(all_latencies, 0.95),
        "latency_p99_ms": _percentile(all_latencies, 0.99),
        "throughput_mb_per_s": totals["routed_size_mb"] / max(totals["simulation_time_ms"] / 1000.0, 1e-9),
        "routed_size_mb": totals["routed_size_mb"],
        "dropped_size_mb": totals["dropped_size_mb"],
        "byte_drop_rate": totals["dropped_size_mb"]
        / max(totals["routed_size_mb"] + totals["dropped_size_mb"], 1e-9),
        "simulation_time_s": totals["simulation_time_ms"] / 1000.0,
        "env_completed_flows": totals["env_completed_flows"],
        "env_dropped_flows": totals["env_dropped_flows"],
        "env_total_routed_mb": totals["env_total_routed_mb"],
        "env_total_dropped_mb": totals["env_total_dropped_mb"],
    }
    for action in range(max_action_dim):
        row[f"action_{action}_ratio"] = action_counts[str(action)] / steps
    for group in sorted(grouped_totals):
        grouped = grouped_totals[group]
        group_steps = max(1.0, grouped["steps"])
        group_bytes = grouped["routed_size_mb"] + grouped["dropped_size_mb"]
        prefix = f"{group}_"
        row[f"{prefix}steps"] = int(grouped["steps"])
        row[f"{prefix}avg_latency_ms"] = grouped["latency_ms"] / group_steps
        row[f"{prefix}latency_p50_ms"] = _percentile(grouped_latencies[group], 0.50)
        row[f"{prefix}latency_p95_ms"] = _percentile(grouped_latencies[group], 0.95)
        row[f"{prefix}latency_p99_ms"] = _percentile(grouped_latencies[group], 0.99)
        row[f"{prefix}deadline_miss_rate"] = grouped["deadline_missed"] / group_steps
        row[f"{prefix}drop_rate"] = grouped["dropped"] / group_steps
        row[f"{prefix}byte_drop_rate"] = grouped["dropped_size_mb"] / max(group_bytes, 1e-9)
        row[f"{prefix}avg_hops"] = grouped["hops"] / group_steps
        row[f"{prefix}avg_controllable_queue_delay_ms"] = (
            grouped["controllable_queue_delay_ms"] / group_steps
        )
        for action in range(max_action_dim):
            row[f"{prefix}action_{action}_ratio"] = (
                grouped[f"action_{action}"] / group_steps
            )
    if trace_path is not None:
        write_json(trace, Path(trace_path))
        row["trace_file"] = str(Path(trace_path))
    return row


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-seed rows into mean/std columns."""

    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("policy", "unknown"))].append(row)
    summary: List[Dict[str, Any]] = []
    for policy, policy_rows in grouped.items():
        result: Dict[str, Any] = {"policy": policy, "num_seeds": len(policy_rows)}
        keys = sorted({key for row in policy_rows for key in row.keys()})
        for key in keys:
            if key in {"policy", "seed", "trace_file"}:
                continue
            values: List[float] = []
            for row in policy_rows:
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError):
                    values = []
                    break
                if not math.isfinite(value):
                    value = 0.0
                values.append(value)
            if not values:
                continue
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
            result[f"{key}_mean"] = float(mean)
            result[f"{key}_std"] = float(math.sqrt(variance))
        summary.append(result)
    return summary


def sort_summary(summary: Sequence[Mapping[str, Any]], order: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    order_map = {str(name): index for index, name in enumerate(order or [])}
    return [
        dict(row)
        for row in sorted(summary, key=lambda row: order_map.get(str(row.get("policy", "")), 999))
    ]


def write_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    rows = [dict(row) for row in rows]
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if np is not None and isinstance(value, np.ndarray):
        return value.tolist()
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, default=_json_default)


def moving_average(values: Sequence[float], window: int = 10):
    if np is None:
        values = list(float(value) for value in values)
        window = max(1, int(window))
        return [sum(values[max(0, index - window + 1) : index + 1]) / min(index + 1, window) for index in range(len(values))]
    array = np.asarray(values, dtype=float)
    window = max(1, int(window))
    if len(array) < window:
        return array
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(array, kernel, mode="valid")


def _require_plotting() -> None:
    if plt is None:
        raise RuntimeError("matplotlib is required for plots; install requirements.txt")


def _label(policy: Any) -> str:
    return str(policy).replace("_", " ")


def plot_comparison(summary: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Write latency, deadline, drop and utilization comparison panels."""

    _require_plotting()
    rows = list(summary)
    labels = [_label(row.get("policy", "")) for row in rows]
    metrics = [
        ("avg_latency_ms", "平均端到端时延 (ms)", False),
        ("deadline_miss_rate", "截止时间违约率", True),
        ("drop_rate", "丢弃率", True),
        ("avg_mean_link_utilization", "平均链路利用率", False),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (key, title, percent) in zip(axes.flat, metrics):
        means = [_float(row.get(f"{key}_mean", 0.0)) for row in rows]
        errors = [_float(row.get(f"{key}_std", 0.0)) for row in rows]
        if percent:
            means = [100.0 * value for value in means]
            errors = [100.0 * value for value in errors]
        axis.bar(range(len(labels)), means, yerr=errors, capsize=3, color="#2f6f9f", alpha=0.88)
        axis.set_title(title)
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.25)
        if percent:
            axis.set_ylabel("百分比 (%)")
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_traffic_class_comparison(
    summary: Sequence[Mapping[str, Any]], path: str | Path
) -> None:
    """Compare latency and reliability separately for mice and elephant flows."""

    _require_plotting()
    rows = list(summary)
    labels = [_label(row.get("policy", "")) for row in rows]
    x = np.arange(len(rows), dtype=float) if np is not None else list(range(len(rows)))
    width = 0.36
    panels = [
        ("avg_latency_ms", "分类平均端到端时延", "ms", False),
        ("latency_p95_ms", "分类 P95 端到端时延", "ms", False),
        ("deadline_miss_rate", "分类截止时间违约率", "%", True),
        ("avg_hops", "分类平均路径跳数", "跳", False),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for axis, (metric, title, unit, percent) in zip(axes.flat, panels):
        mice = [_float(row.get(f"mice_{metric}_mean", 0.0)) for row in rows]
        elephant = [_float(row.get(f"elephant_{metric}_mean", 0.0)) for row in rows]
        if percent:
            mice = [100.0 * value for value in mice]
            elephant = [100.0 * value for value in elephant]
        left = [float(value) - width / 2.0 for value in x]
        right = [float(value) + width / 2.0 for value in x]
        axis.bar(left, mice, width=width, color="#2a9d8f", label="老鼠流")
        axis.bar(right, elephant, width=width, color="#e76f51", label="大象流")
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.set_xticks(list(x), labels, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_action_distribution(summary: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Write a stacked chart of routing-intent proportions."""

    _require_plotting()
    rows = list(summary)
    labels = [_label(row.get("policy", "")) for row in rows]
    action_keys = sorted(
        {
            key[: -len("_ratio_mean")]
            for row in rows
            for key in row
            if key.endswith("_ratio_mean") and key.startswith("action_")
        },
        key=lambda key: int(re.search(r"(\d+)$", key).group(1)) if re.search(r"(\d+)$", key) else 999,
    )
    if not action_keys:
        action_keys = ["action_0"]
    colors = ["#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf"]
    figure, axis = plt.subplots(figsize=(11, 5.5))
    bottom = [0.0] * len(rows)
    for index, key in enumerate(action_keys):
        values = [_float(row.get(f"{key}_ratio_mean", 0.0)) for row in rows]
        axis.bar(labels, values, bottom=bottom, label=key.replace("action_", "动作 "), color=colors[index % len(colors)])
        bottom = [left + value for left, value in zip(bottom, values)]
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("比例")
    axis.set_title("不同策略的路由动作分布")
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=min(4, len(action_keys)))
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_topology(env_or_config: Any, path: str | Path) -> None:
    """Render the public node/link topology for the experiment report."""

    _require_plotting()
    env = env_or_config
    if isinstance(env_or_config, (Mapping, str, Path)):
        env = _make_env(env_or_config, 0)
    nodes = getattr(env, "nodes", {})
    links = getattr(env, "links", {})
    figure, axis = plt.subplots(figsize=(10, 7))
    positions: Dict[str, Tuple[float, float]] = {}
    for index, (node_id, node) in enumerate(nodes.items()):
        x = getattr(node, "x", None)
        y = getattr(node, "y", None)
        if isinstance(node, Mapping):
            x = node.get("x", x)
            y = node.get("y", y)
        if x is None or y is None:
            angle = 2.0 * math.pi * index / max(1, len(nodes))
            x, y = math.cos(angle), math.sin(angle)
        positions[str(node_id)] = (float(x), float(y))
    for link_id, link in links.items():
        u = getattr(link, "u", None)
        v = getattr(link, "v", None)
        if isinstance(link, Mapping):
            u = link.get("u", u)
            v = link.get("v", v)
        if u not in positions or v not in positions:
            continue
        x1, y1 = positions[str(u)]
        x2, y2 = positions[str(v)]
        axis.plot([x1, x2], [y1, y2], color="#bdbdbd", linewidth=0.8, alpha=0.65, zorder=1)
    role_colors = {
        "host": "#66c2a5",
        "edge": "#3288bd",
        "leaf": "#3288bd",
        "aggregation": "#5e4fa2",
        "spine": "#5e4fa2",
        "core": "#d53e4f",
        "gateway": "#fdae61",
    }
    seen_roles: set[str] = set()
    for node_id, node in nodes.items():
        role = getattr(node, "role", "node")
        if isinstance(node, Mapping):
            role = node.get("role", role)
        role = str(role)
        x, y = positions[str(node_id)]
        axis.scatter([x], [y], s=42 if role == "host" else 78, color=role_colors.get(role, "#7570b3"), label=role if role not in seen_roles else None, zorder=3)
        seen_roles.add(role)
    axis.set_title(f"数据中心网络拓扑 ({getattr(env, 'topology_name', 'network')})")
    axis.set_xlabel("归一化 X")
    axis.set_ylabel("归一化 Y")
    axis.grid(alpha=0.15)
    axis.legend(frameon=False, fontsize=8, ncol=3)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


__all__ = [
    "SEED_SCHEME_VERSION",
    "SEED_STREAM_IDS",
    "derive_episode_seed",
    "seed_derivation_metadata",
    "validate_root_seeds",
    "build_reproducibility_metadata",
    "set_global_seed",
    "evaluate_policy",
    "aggregate_metrics",
    "sort_summary",
    "write_csv",
    "write_json",
    "moving_average",
    "plot_comparison",
    "plot_traffic_class_comparison",
    "plot_action_distribution",
    "plot_topology",
]
