"""Reference routing policies used by the thesis experiments.

The network environment exposes up to four distinct physical path actions.
Keeping the policies in this module makes comparisons reproducible and
prevents the DQN training loop from containing hand-written baselines.

Every policy implements ``act(env, state) -> int``.  ``state`` is accepted for
API compatibility with the DQN agent; model-free baselines inspect only the
currently selected flow and the public environment metrics.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


POLICY_ORDER = [
    "DQN",
    "OracleGreedy",
    "TrafficEngineered",
    "CapacityAware",
    "LeastLoaded",
    "ShortestPath",
    "ECMP",
    "FlowAware",
    "LatencyDeadline",
    "Random",
]


def _action_count(env: Any) -> int:
    """Return an environment's action count with Gym-style fallbacks."""

    value = getattr(env, "action_dim", None)
    if value is None:
        value = getattr(env, "num_actions", None)
    if value is None and getattr(env, "action_space", None) is not None:
        value = getattr(env.action_space, "n", None)
    if value is None:
        raise AttributeError("environment must expose action_dim or action_space.n")
    return max(1, int(value))


def _rng_integer(env: Any, high: int) -> int:
    """Sample policy randomness without changing the workload RNG stream."""

    high = max(1, int(high))
    rng = getattr(env, "policy_rng", None)
    if rng is None:
        rng = getattr(env, "rng", None)
    if rng is not None:
        integers = getattr(rng, "integers", None)
        if callable(integers):
            return int(integers(high))
        randrange = getattr(rng, "randrange", None)
        if callable(randrange):
            return int(randrange(high))
    return random.randrange(high)


def _feasible_actions(env: Any) -> List[int]:
    """Return the action mask if available, otherwise all actions."""

    count = _action_count(env)
    mask: Any = None
    getter = getattr(env, "get_action_mask", None)
    if callable(getter):
        try:
            mask = getter()
        except (AttributeError, RuntimeError, ValueError, TypeError):
            mask = None
    if mask is None:
        mask = getattr(env, "action_mask", None)
        if callable(mask):
            try:
                mask = mask()
            except (AttributeError, RuntimeError, ValueError, TypeError):
                mask = None
    if mask is None:
        return list(range(count))
    try:
        feasible = [index for index, allowed in enumerate(mask) if bool(allowed)]
    except TypeError:
        feasible = []
    feasible = [index for index in feasible if 0 <= index < count]
    return feasible or list(range(count))


def _valid_action(env: Any, action: int) -> int:
    """Keep a policy action inside the current action space and mask."""

    count = _action_count(env)
    action = int(action)
    if action < 0 or action >= count:
        action = min(max(action, 0), count - 1)
    feasible = _feasible_actions(env)
    if action in feasible:
        return action
    return int(feasible[0])


def _metric(env: Any, action: int) -> Mapping[str, Any]:
    """Read predicted metrics using the environment's public API."""

    estimator = getattr(env, "estimate_action_metrics", None)
    if callable(estimator):
        try:
            result = estimator(int(action))
            if isinstance(result, Mapping):
                return result
        except (AttributeError, RuntimeError, ValueError, TypeError, KeyError):
            pass
    action_metrics = getattr(env, "action_metrics", None)
    if callable(action_metrics):
        try:
            result = action_metrics()
            if result and int(action) < len(result):
                item = result[int(action)]
                if isinstance(item, Mapping):
                    return item
        except (AttributeError, RuntimeError, ValueError, TypeError, KeyError):
            pass
    return {}


def _number(value: Any, default: float = float("inf")) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


class RandomPolicy:
    """Uniformly select one of the currently feasible routing intents."""

    name = "Random"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        feasible = _feasible_actions(env)
        return int(feasible[_rng_integer(env, len(feasible))])


class FixedActionPolicy:
    """Always select one routing intent (useful for ablations)."""

    def __init__(self, action: int, name: Optional[str] = None):
        self.action = int(action)
        self.name = str(name) if name else f"FixedAction{self.action}"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        return _valid_action(env, self.action)


def _best_action(env: Any, score) -> int:
    actions = _feasible_actions(env)
    ranked = [(score(_metric(env, action), action), action) for action in actions]
    return int(min(ranked)[1]) if ranked else 0


class ShortestPathPolicy:
    """Static shortest path; queue state is deliberately not consulted."""

    name = "ShortestPath"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        return _best_action(
            env,
            lambda metrics, action: (
                _number(metrics.get("propagation_ms"), 1e9),
                _number(metrics.get("hops"), 1e9),
                action,
            ),
        )


class ECMPPolicy:
    """Deterministic per-flow hashing over equal-cost shortest paths."""

    name = "ECMP"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        feasible = _feasible_actions(env)
        hop_counts = {
            action: int(_number(_metric(env, action).get("hops"), 1e9))
            for action in feasible
        }
        minimum_hops = min(hop_counts.values(), default=0)
        shortest = sorted(
            action for action, hops in hop_counts.items() if hops == minimum_hops
        )
        if not shortest:
            return 0
        flow = getattr(env, "current_flow", None)
        flow_id = int(getattr(flow, "flow_id", 0))
        return int(shortest[flow_id % len(shortest)])


class LeastLoadedPolicy:
    """Choose the path with the lowest controllable-fabric load."""

    name = "LeastLoaded"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        return _best_action(
            env,
            lambda metrics, action: (
                _number(metrics.get("controllable_max_link_utilization"), 1e9),
                _number(metrics.get("controllable_queue_delay_ms"), 1e9),
                _number(metrics.get("hops"), 1e9),
                action,
            ),
        )


class CapacityAwarePolicy:
    """Maximize residual capacity on links that differ between candidates."""

    name = "CapacityAware"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        return _best_action(
            env,
            lambda metrics, action: (
                -_number(
                    metrics.get("controllable_residual_bottleneck_ratio"), -1.0
                ),
                _number(metrics.get("controllable_queue_delay_ms"), 1e9),
                _number(metrics.get("hops"), 1e9),
                action,
            ),
        )


class TrafficEngineeredPolicy:
    """Fixed-weight online traffic-engineering heuristic."""

    name = "TrafficEngineered"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        flow = getattr(env, "current_flow", None)
        deadline = max(1.0, _number(getattr(flow, "deadline_ms", 1000.0), 1000.0))
        is_mice = str(getattr(flow, "flow_type", "mice")).lower() == "mice"

        def score(metrics: Mapping[str, Any], action: int):
            routing_delay = _number(metrics.get("routing_latency_ms"), 1e9) / deadline
            load = _number(metrics.get("controllable_max_link_utilization"), 1e9)
            hops = _number(metrics.get("hops"), 1e9)
            weighted = (
                (1.5 if is_mice else 0.65) * routing_delay
                + (0.45 if is_mice else 1.20) * load
                + (0.20 if is_mice else 0.03) * hops
            )
            return (weighted, routing_delay, action)

        return _best_action(env, score)


class OracleGreedyPolicy:
    """Choose the feasible intent with the lowest predicted environment cost.

    This is an *oracle* baseline because it can inspect the simulator's
    one-step path estimates.  It is not used as a DQN input and therefore
    remains a useful upper-bound reference for the learned policy.
    """

    name = "OracleGreedy"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        actions = _feasible_actions(env)
        scored = []
        for action in actions:
            metrics = _metric(env, action)
            feasible = bool(metrics.get("feasible", True))
            # Feasibility is ordered first so a saturated path is never chosen
            # over a valid alternative merely because it has a finite estimate.
            score = _number(metrics.get("cost"), default=1e9)
            latency = _number(metrics.get("latency_ms"), default=1e9)
            scored.append((0 if feasible else 1, score, latency, action))
        return int(min(scored)[-1]) if scored else 0


class GreedyPolicy(OracleGreedyPolicy):
    """Backward-compatible short name for :class:`OracleGreedyPolicy`."""

    name = "Greedy"


class FlowAwarePolicy:
    """Match policy intent to traffic class and direction.

    Elephant east-west flows favour residual capacity and congestion-aware
    routing; latency-sensitive mice and north-south flows favour the shortest
    path.  If an intended action is masked, the policy falls back to the least
    loaded feasible action.
    """

    name = "FlowAware"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        flow = getattr(env, "current_flow", None)
        flow_type = str(getattr(flow, "flow_type", "mice")).lower()
        direction = str(getattr(flow, "direction", "north_south")).lower()
        if flow_type == "elephant" and direction == "east_west":
            return CapacityAwarePolicy().act(env)
        if flow_type == "elephant":
            return LeastLoadedPolicy().act(env)
        return ShortestPathPolicy().act(env)


class LatencyDeadlinePolicy:
    """Greedy latency policy with an explicit deadline-risk tie breaker."""

    name = "LatencyDeadline"

    def act(self, env: Any, state: Any = None) -> int:
        del state
        actions = _feasible_actions(env)
        flow = getattr(env, "current_flow", None)
        deadline = _number(getattr(flow, "deadline_ms", 1e9), 1e9)
        scored = []
        for action in actions:
            metrics = _metric(env, action)
            latency = _number(metrics.get("latency_ms"), 1e9)
            miss = bool(metrics.get("deadline_missed", latency > deadline))
            hops = _number(metrics.get("hops"), 1e9)
            scored.append((1 if miss else 0, latency, hops, action))
        return int(min(scored)[-1]) if scored else 0


class AgentPolicy:
    """Adapter that evaluates a trained DQN through the same policy API."""

    def __init__(self, agent: Any, name: str = "DQN"):
        self.agent = agent
        self.name = str(name)

    def act(self, env: Any, state: Any = None) -> int:
        selector = getattr(self.agent, "select_action", None)
        if not callable(selector):
            raise TypeError("agent must expose select_action(state, ...)")
        mask = None
        getter = getattr(env, "get_action_mask", None)
        if callable(getter):
            try:
                mask = getter()
            except (AttributeError, RuntimeError, ValueError, TypeError):
                mask = None
        try:
            return _valid_action(env, int(selector(state, epsilon=0.0, action_mask=mask)))
        except TypeError:
            return _valid_action(env, int(selector(state, epsilon=0.0)))


def default_baselines(
    include_oracle: bool = True,
    include_flow_aware: bool = True,
    action_dim: Optional[int] = None,
) -> List[Any]:
    """Return the deterministic policy order used in tables and plots."""

    policies: List[Any] = []
    if include_oracle:
        policies.append(OracleGreedyPolicy())
    policies.extend(
        [
            TrafficEngineeredPolicy(),
            CapacityAwarePolicy(),
            LeastLoadedPolicy(),
            ShortestPathPolicy(),
            ECMPPolicy(),
        ]
    )
    if include_flow_aware:
        policies.append(FlowAwarePolicy())
    policies.extend([LatencyDeadlinePolicy(), RandomPolicy()])
    return policies


__all__ = [
    "POLICY_ORDER",
    "RandomPolicy",
    "FixedActionPolicy",
    "ShortestPathPolicy",
    "ECMPPolicy",
    "LeastLoadedPolicy",
    "CapacityAwarePolicy",
    "TrafficEngineeredPolicy",
    "OracleGreedyPolicy",
    "GreedyPolicy",
    "FlowAwarePolicy",
    "LatencyDeadlinePolicy",
    "AgentPolicy",
    "default_baselines",
]
