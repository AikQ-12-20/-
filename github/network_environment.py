"""Data-center network load-balancing simulation environment.

The environment is intentionally dependency-light.  It models a configurable
fat-tree or leaf-spine topology with finite-capacity links, a small flow
queue, and a fluid link queue.  Each decision routes one flow over one of a
set of candidate paths.  ``numpy`` is used when available, but the simulator
falls back to the Python standard library so that topology and smoke tests can
run in a minimal installation.

The model is suitable for a DQN policy, but does not require Gymnasium.  The
main API mirrors the compact API used by the other thesis experiments::

    env = NetworkLoadBalancingEnv(config, seed=42)
    state, info = env.reset()
    next_state, reward, done, info = env.step(action)

``step_gymnasium`` is provided for callers that prefer the five-value
``(observation, reward, terminated, truncated, info)`` convention.

This is a research prototype rather than a packet-level network emulator.  A
link queue stores megabytes waiting for service; on every slot the queue is
drained by the link's finite bandwidth.  Consequently large, long-lived
elephant flows create persistent congestion while small mice flows are more
sensitive to path latency and hop count.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # numpy is useful, but is not required to inspect or smoke-test a run.
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in minimal installs
    np = None  # type: ignore[assignment]


ACTION_NAMES: Tuple[str, ...] = (
    "primary_shortest_path",
    "alternate_shortest_path",
    "diverse_shortest_path",
    "detour_path",
)
FLOW_TYPES: Tuple[str, ...] = ("elephant", "mice")
TRAFFIC_DIRECTIONS: Tuple[str, ...] = ("east_west", "north_south")


@dataclass
class Node:
    """A topology node."""

    node_id: str
    role: str
    pod: Optional[int] = None
    x: float = 0.0
    y: float = 0.0


@dataclass
class Link:
    """An undirected link and its current fluid queue."""

    link_id: str
    u: str
    v: str
    capacity_mbps: float
    latency_ms: float
    queue_mb: float = 0.0
    bytes_served_mb: float = 0.0
    bytes_dropped_mb: float = 0.0

    @property
    def utilization(self) -> float:
        """Instantaneous queue utilization is populated by the environment."""

        # The environment sets/reads this through ``queue_utilization``.  A
        # property is kept for a convenient public link representation.
        window_mb = max(self.capacity_mbps * 2.0 / 8.0, 1e-9)
        return max(0.0, self.queue_mb / window_mb)


@dataclass
class Flow:
    """A queued data-center flow."""

    flow_id: int
    src: str
    dst: str
    flow_type: str
    direction: str
    size_mb: float
    remaining_mb: float
    deadline_ms: float
    created_step: int
    created_time_ms: float
    waiting_ms: float = 0.0


class _SimpleSpace:
    """Small stand-in for Gym spaces used when Gymnasium is not installed."""

    def __init__(self, shape: Optional[Tuple[int, ...]] = None, n: Optional[int] = None):
        self.shape = shape
        self.n = n


def _as_float_list(value: Any, default: Sequence[float]) -> List[float]:
    if value is None:
        return [float(item) for item in default]
    if isinstance(value, (int, float)):
        return [float(value), float(value)]
    result = [float(item) for item in value]
    if not result:
        return [float(item) for item in default]
    if len(result) == 1:
        result = [result[0], result[0]]
    return result


class NetworkLoadBalancingEnv:
    """Finite-bandwidth data-center network routing environment.

    Parameters are accepted as a mapping or as a path to a JSON file.  The
    most important keys are ``topology`` (``fat_tree`` or ``leaf_spine``),
    ``k``/``num_leaf``/``num_spine``, ``num_candidate_paths``, ``slot_ms``,
    ``flow_arrival_rate`` and the elephant/mice size ranges.

    Action indices address distinct physical candidates across topologies:

    * ``0``: the primary shortest path;
    * ``1`` and ``2``: link-diverse alternate shortest paths;
    * ``3``: a link-diverse path with up to ``path_extra_hops`` extra hops.

    ``estimate_action_metrics`` exposes the exact physical-path metrics used
    by the reward, which makes the environment useful for reproducible
    baselines and experiment traces.
    """

    def __init__(self, config: Optional[Mapping[str, Any] | str | Path] = None, seed: Optional[int] = None):
        self.config = self._load_config(config)
        self.seed = int(seed if seed is not None else self.config.get("seed", 0))
        self._use_numpy = np is not None
        self.rng = np.random.default_rng(self.seed) if self._use_numpy else random.Random(self.seed)
        # Policy randomness must never advance the traffic/workload generator.
        # Otherwise a random routing policy is evaluated on different flows.
        policy_seed = self.seed + 1_000_003
        self.policy_rng = np.random.default_rng(policy_seed) if self._use_numpy else random.Random(policy_seed)

        self.topology_name = str(
            self.config.get("topology", self.config.get("topology_type", "fat_tree"))
        ).lower().replace("-", "_")
        if self.topology_name in {"leafspine", "leaf_spine_network"}:
            self.topology_name = "leaf_spine"
        if self.topology_name not in {"fat_tree", "leaf_spine"}:
            raise ValueError("topology must be 'fat_tree' or 'leaf_spine'")

        self.episode_length = int(self.config.get("episode_length", 120))
        self.slot_ms = float(self.config.get("slot_ms", 100.0))
        if self.slot_ms <= 0.0:
            raise ValueError("slot_ms must be positive")
        self.slot_seconds = self.slot_ms / 1000.0
        self.max_queue_length = int(self.config.get("max_queue_length", 80))
        self.max_wait_ms = float(self.config.get("max_wait_ms", 5000.0))
        self.num_candidate_paths = int(
            max(1, self.config.get("num_candidate_paths", len(ACTION_NAMES)))
        )
        self.max_paths_per_pair = int(max(2, self.config.get("max_paths_per_pair", 48)))
        self.max_path_hops = int(max(2, self.config.get("max_path_hops", 12)))
        self.path_extra_hops = int(max(0, self.config.get("path_extra_hops", 2)))
        self.queue_window_ms = float(self.config.get("queue_window_ms", 2000.0))
        self.service_efficiency = float(
            min(1.0, max(0.05, self.config.get("service_efficiency", 0.92)))
        )
        # Admission is deliberately more permissive than the 100% utilization
        # point: an elephant flow can legitimately occupy several service
        # windows while it drains.  Congestion above 1.0 is still reflected in
        # the reward and state; this threshold only controls hard queue drops.
        self.max_link_utilization = float(
            max(1.0, self.config.get("max_link_utilization", 4.0))
        )
        self.state_link_summary_count = int(
            max(1, self.config.get("state_link_summary_count", 8))
        )

        self.elephant_probability = float(
            min(1.0, max(0.0, self.config.get("elephant_probability", 0.30)))
        )
        self.east_west_probability = float(
            min(1.0, max(0.0, self.config.get("east_west_probability", 0.70)))
        )
        self.elephant_east_west_probability = float(
            min(
                1.0,
                max(
                    0.0,
                    self.config.get(
                        "elephant_east_west_probability", self.east_west_probability
                    ),
                ),
            )
        )
        self.mice_east_west_probability = float(
            min(
                1.0,
                max(
                    0.0,
                    self.config.get(
                        "mice_east_west_probability", self.east_west_probability
                    ),
                ),
            )
        )
        self.flow_arrival_rate = float(
            max(0.0, self.config.get("flow_arrival_rate", self.config.get("arrival_rate_per_step", 0.85)))
        )
        self.initial_flows = int(max(1, self.config.get("initial_flows", 4)))
        self.elephant_size_range = _as_float_list(
            self.config.get("elephant_size_mb_range"), (180.0, 650.0)
        )
        self.mice_size_range = _as_float_list(
            self.config.get("mice_size_mb_range"), (0.5, 8.0)
        )
        self.elephant_deadline_range = _as_float_list(
            self.config.get("elephant_deadline_ms_range"), (3000.0, 9000.0)
        )
        self.mice_deadline_range = _as_float_list(
            self.config.get("mice_deadline_ms_range"), (180.0, 850.0)
        )
        self.max_flow_size_mb = float(
            max(
                self.elephant_size_range[1],
                self.mice_size_range[1],
                self.config.get("max_flow_size_mb", 1000.0),
            )
        )

        self.latency_weight = float(self.config.get("latency_weight", 1.0))
        self.congestion_weight = float(self.config.get("congestion_weight", 0.75))
        self.deadline_penalty = float(self.config.get("deadline_penalty", 2.0))
        self.drop_penalty = float(self.config.get("drop_penalty", 3.0))
        self.hop_penalty = float(self.config.get("hop_penalty", 0.08))
        self.elephant_core_penalty = float(
            self.config.get("elephant_core_penalty", 0.10)
        )
        self.queue_overflow_penalty = float(
            self.config.get("queue_overflow_penalty", 0.60)
        )
        self.imbalance_penalty = float(self.config.get("imbalance_penalty", 0.12))
        self.mice_latency_weight = float(
            self.config.get("mice_latency_weight", self.latency_weight * 1.5)
        )
        self.elephant_latency_weight = float(
            self.config.get("elephant_latency_weight", self.latency_weight * 0.65)
        )
        self.mice_congestion_weight = float(
            self.config.get("mice_congestion_weight", self.congestion_weight * 0.60)
        )
        self.elephant_congestion_weight = float(
            self.config.get("elephant_congestion_weight", self.congestion_weight * 1.60)
        )
        self.mice_hop_penalty = float(
            self.config.get("mice_hop_penalty", max(self.hop_penalty, 0.20))
        )
        self.elephant_hop_penalty = float(
            self.config.get("elephant_hop_penalty", self.hop_penalty * 0.35)
        )
        self.latency_reference_ms = float(
            max(1.0, self.config.get("latency_reference_ms", 1000.0))
        )
        self.flow_size_reference_mb = float(
            max(1.0, self.config.get("flow_size_reference_mb", self.max_flow_size_mb))
        )

        # Topology containers are public and intentionally simple so a caller
        # can inspect them for a thesis diagram or a custom policy.
        self.nodes: Dict[str, Node] = {}
        self.links: Dict[str, Link] = {}
        self.adjacency: Dict[str, List[Tuple[str, str]]] = {}
        self.host_nodes: List[str] = []
        self.edge_nodes: List[str] = []
        self.aggregation_nodes: List[str] = []
        self.core_nodes: List[str] = []
        self.spine_nodes: List[str] = []
        self.gateway_nodes: Tuple[str, str] = ("gateway_in", "gateway_out")
        self._build_topology()

        self.action_names = tuple(
            list(ACTION_NAMES[: self.num_candidate_paths])
            + [f"candidate_path_{i}" for i in range(len(ACTION_NAMES), self.num_candidate_paths)]
        )
        self.action_dim = self.num_candidate_paths
        self.num_actions = self.action_dim
        self.action_space = _SimpleSpace(n=self.action_dim)

        # State: 10 flow features + 8 global features + a fixed number of
        # link-utilization summaries + 8 features per action preview.
        self.action_feature_dim = 8
        self.state_dim = 10 + 8 + self.state_link_summary_count + self.action_dim * self.action_feature_dim
        self.observation_space = _SimpleSpace(shape=(self.state_dim,))

        self.flow_queue: Deque[Flow] = deque()
        # Compatibility aliases used by small baseline scripts.
        self.pending_flows = self.flow_queue
        self.current_flow: Flow = Flow(0, self.host_nodes[0], self.host_nodes[-1], "mice", "east_west", 1.0, 1.0, 500.0, 0, 0.0)
        self.current_task = self.current_flow
        self.step_count = 0
        self.time_ms = 0.0
        self.next_flow_id = 0
        self.done = False
        self.dropped_flows = 0
        self.completed_flows = 0
        self.total_routed_mb = 0.0
        self.total_dropped_mb = 0.0
        self.total_latency_ms = 0.0
        self.total_deadline_misses = 0
        self.last_reward = 0.0
        self.last_metrics: Dict[str, Any] = {}
        self._completion_events: List[Tuple[float, int, float]] = []
        self._action_metrics_cache_key: Optional[Tuple[int, int, float]] = None
        self._action_metrics_cache: List[Dict[str, Any]] = []
        self.reset(seed=self.seed)

    # ------------------------------------------------------------------
    # Configuration and topology construction
    # ------------------------------------------------------------------
    @staticmethod
    def _load_config(config: Optional[Mapping[str, Any] | str | Path]) -> Dict[str, Any]:
        if config is None:
            return {}
        if isinstance(config, (str, Path)):
            with Path(config).open("r", encoding="utf-8") as file:
                loaded = json.load(file)
            if not isinstance(loaded, dict):
                raise ValueError("configuration JSON must contain an object")
            return dict(loaded)
        return dict(config)

    def _add_node(self, node_id: str, role: str, pod: Optional[int] = None, x: float = 0.0, y: float = 0.0) -> None:
        self.nodes[node_id] = Node(node_id, role, pod, float(x), float(y))
        self.adjacency.setdefault(node_id, [])

    def _add_link(self, link_id: str, u: str, v: str, capacity_mbps: float, latency_ms: float) -> None:
        if u not in self.nodes or v not in self.nodes:
            raise KeyError(f"cannot connect unknown nodes: {u}, {v}")
        link = Link(link_id, u, v, float(max(1e-6, capacity_mbps)), float(max(0.0, latency_ms)))
        self.links[link_id] = link
        self.adjacency[u].append((v, link_id))
        self.adjacency[v].append((u, link_id))

    def _link_capacity(self, key: str, default: float) -> float:
        return float(self.config.get(key, default))

    def _build_topology(self) -> None:
        if self.topology_name == "fat_tree":
            self._build_fat_tree()
        else:
            self._build_leaf_spine()
        # Gateways make North-South traffic explicit.  They attach to the
        # highest switching tier, so host-to-gateway paths have a realistic
        # core/backbone segment.
        gateway_positions = {
            self.gateway_nodes[0]: (0.03, 0.06),
            self.gateway_nodes[1]: (0.97, 0.06),
        }
        for gateway in self.gateway_nodes:
            x, y = gateway_positions.get(gateway, (0.5, 0.06))
            self._add_node(gateway, "gateway", x=x, y=y)
        upper_nodes = self.core_nodes if self.topology_name == "fat_tree" else self.spine_nodes
        gateway_capacity = self._link_capacity("gateway_bandwidth_mbps", 20000.0)
        gateway_latency = float(self.config.get("gateway_latency_ms", 8.0))
        for gateway in self.gateway_nodes:
            for index, upper in enumerate(upper_nodes):
                self._add_link(
                    f"{gateway}-{upper}", gateway, upper, gateway_capacity, gateway_latency
                )

    def _build_fat_tree(self) -> None:
        k = int(self.config.get("k", self.config.get("fat_tree_k", 4)))
        if k < 2 or k % 2:
            raise ValueError("fat-tree k must be an even integer >= 2")
        half = k // 2
        host_capacity = self._link_capacity("host_edge_bandwidth_mbps", 1000.0)
        edge_agg_capacity = self._link_capacity("edge_aggregation_bandwidth_mbps", 10000.0)
        agg_core_capacity = self._link_capacity("aggregation_core_bandwidth_mbps", 10000.0)
        host_latency = float(self.config.get("host_edge_latency_ms", 0.25))
        edge_agg_latency = float(self.config.get("edge_aggregation_latency_ms", 0.8))
        agg_core_latency = float(self.config.get("aggregation_core_latency_ms", 1.2))

        for pod in range(k):
            for edge_index in range(half):
                edge = f"edge_{pod}_{edge_index}"
                self._add_node(edge, "edge", pod, (pod + 0.5) / k, (edge_index + 0.5) / half)
                self.edge_nodes.append(edge)
                for host_index in range(half):
                    host = f"host_{pod}_{edge_index}_{host_index}"
                    self._add_node(host, "host", pod, (pod + 0.5) / k, (edge_index + 0.2 + 0.6 * (host_index + 1) / (half + 1)) / half)
                    self.host_nodes.append(host)
                    self._add_link(f"{host}-{edge}", host, edge, host_capacity, host_latency)
            for agg_index in range(half):
                aggregation = f"agg_{pod}_{agg_index}"
                self._add_node(aggregation, "aggregation", pod, (pod + 0.5) / k, (agg_index + 0.5) / half)
                self.aggregation_nodes.append(aggregation)
                for edge_index in range(half):
                    edge = f"edge_{pod}_{edge_index}"
                    self._add_link(f"{edge}-{aggregation}", edge, aggregation, edge_agg_capacity, edge_agg_latency)

        for group in range(half):
            for index in range(half):
                core = f"core_{group}_{index}"
                self._add_node(core, "core", None, (group + 0.5) / half, (index + 0.5) / half)
                self.core_nodes.append(core)
        # Core(group,index) connects to aggregation index ``group`` in every
        # pod, yielding the canonical k-ary fat-tree wiring.
        for pod in range(k):
            for agg_index in range(half):
                aggregation = f"agg_{pod}_{agg_index}"
                for group in range(half):
                    core = f"core_{group}_{agg_index}"
                    self._add_link(f"{aggregation}-{core}", aggregation, core, agg_core_capacity, agg_core_latency)

    def _build_leaf_spine(self) -> None:
        num_leaf = int(self.config.get("num_leaf", self.config.get("num_leaves", 4)))
        num_spine = int(self.config.get("num_spine", self.config.get("num_spines", 2)))
        hosts_per_leaf = int(self.config.get("hosts_per_leaf", 4))
        if num_leaf < 1 or num_spine < 1 or hosts_per_leaf < 1:
            raise ValueError("leaf-spine counts must be positive")
        host_capacity = self._link_capacity("host_leaf_bandwidth_mbps", 1000.0)
        spine_capacity = self._link_capacity("leaf_spine_bandwidth_mbps", 10000.0)
        host_latency = float(self.config.get("host_leaf_latency_ms", 0.25))
        spine_latency = float(self.config.get("leaf_spine_latency_ms", 1.0))
        for leaf_index in range(num_leaf):
            leaf = f"leaf_{leaf_index}"
            self._add_node(leaf, "leaf", leaf_index, (leaf_index + 0.5) / num_leaf, 0.35)
            self.edge_nodes.append(leaf)
            for host_index in range(hosts_per_leaf):
                host = f"host_{leaf_index}_{host_index}"
                self._add_node(host, "host", leaf_index, (leaf_index + 0.5) / num_leaf, 0.1 + 0.1 * host_index)
                self.host_nodes.append(host)
                self._add_link(f"{host}-{leaf}", host, leaf, host_capacity, host_latency)
        for spine_index in range(num_spine):
            spine = f"spine_{spine_index}"
            self._add_node(spine, "spine", None, (spine_index + 0.5) / num_spine, 0.75)
            self.spine_nodes.append(spine)
        for leaf in self.edge_nodes:
            for spine in self.spine_nodes:
                self._add_link(f"{leaf}-{spine}", leaf, spine, spine_capacity, spine_latency)

    # ------------------------------------------------------------------
    # Randomness and flow generation
    # ------------------------------------------------------------------
    def _random(self) -> float:
        return float(self.rng.random()) if self._use_numpy else float(self.rng.random())

    def _uniform(self, low: float, high: float) -> float:
        if self._use_numpy:
            return float(self.rng.uniform(low, high))
        return float(self.rng.uniform(low, high))

    def _integers(self, low: int, high: int) -> int:
        if self._use_numpy:
            return int(self.rng.integers(low, high))
        return int(self.rng.randrange(low, high))

    def _poisson(self, mean: float) -> int:
        mean = max(0.0, float(mean))
        if mean <= 0.0:
            return 0
        if self._use_numpy:
            return int(self.rng.poisson(mean))
        # Knuth's exact sampler is adequate for the small arrival rates used
        # here and keeps the fallback deterministic.
        limit = math.exp(-mean)
        product = 1.0
        count = 0
        while product > limit and count < 10000:
            count += 1
            product *= self._random()
        return count - 1

    def _choice(self, values: Sequence[str]) -> str:
        if not values:
            raise ValueError("cannot choose from an empty sequence")
        return values[self._integers(0, len(values))]

    def _sample_endpoints(self, direction: str) -> Tuple[str, str]:
        if direction == "north_south":
            host = self._choice(self.host_nodes)
            if self._random() < 0.5:
                return self.gateway_nodes[0], host
            return host, self.gateway_nodes[1]
        src = self._choice(self.host_nodes)
        dst = self._choice(self.host_nodes)
        while dst == src and len(self.host_nodes) > 1:
            dst = self._choice(self.host_nodes)
        return src, dst

    def _new_flow(self) -> Flow:
        flow_type = "elephant" if self._random() < self.elephant_probability else "mice"
        east_west_probability = (
            self.elephant_east_west_probability
            if flow_type == "elephant"
            else self.mice_east_west_probability
        )
        direction = "east_west" if self._random() < east_west_probability else "north_south"
        src, dst = self._sample_endpoints(direction)
        if flow_type == "elephant":
            size = self._uniform(self.elephant_size_range[0], self.elephant_size_range[1])
            deadline = self._uniform(self.elephant_deadline_range[0], self.elephant_deadline_range[1])
        else:
            size = self._uniform(self.mice_size_range[0], self.mice_size_range[1])
            deadline = self._uniform(self.mice_deadline_range[0], self.mice_deadline_range[1])
        flow = Flow(
            flow_id=self.next_flow_id,
            src=src,
            dst=dst,
            flow_type=flow_type,
            direction=direction,
            size_mb=float(size),
            remaining_mb=float(size),
            deadline_ms=float(deadline),
            created_step=self.step_count,
            created_time_ms=self.time_ms,
        )
        self.next_flow_id += 1
        return flow

    def enqueue_flow(
        self,
        src: str,
        dst: str,
        size_mb: float,
        flow_type: str = "mice",
        direction: str = "east_west",
        deadline_ms: Optional[float] = None,
    ) -> Flow:
        """Insert a deterministic flow for tests or controlled experiments."""

        if src not in self.nodes or dst not in self.nodes or src == dst:
            raise ValueError("src and dst must be distinct topology nodes")
        flow_type = str(flow_type).lower()
        direction = str(direction).lower().replace("-", "_")
        if flow_type not in FLOW_TYPES:
            raise ValueError(f"flow_type must be one of {FLOW_TYPES}")
        if direction not in TRAFFIC_DIRECTIONS:
            raise ValueError(f"direction must be one of {TRAFFIC_DIRECTIONS}")
        if deadline_ms is None:
            deadline_ms = (
                self.elephant_deadline_range[1]
                if flow_type == "elephant"
                else self.mice_deadline_range[1]
            )
        flow = Flow(
            self.next_flow_id,
            str(src),
            str(dst),
            flow_type,
            direction,
            float(max(1e-6, size_mb)),
            float(max(1e-6, size_mb)),
            float(max(1e-6, deadline_ms)),
            self.step_count,
            self.time_ms,
        )
        self.next_flow_id += 1
        if len(self.flow_queue) < self.max_queue_length:
            self.flow_queue.append(flow)
            self._invalidate_action_cache()
        return flow

    # ------------------------------------------------------------------
    # Public episode API
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[Mapping[str, Any]] = None):
        del options
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed) if self._use_numpy else random.Random(self.seed)
            policy_seed = self.seed + 1_000_003
            self.policy_rng = np.random.default_rng(policy_seed) if self._use_numpy else random.Random(policy_seed)
        self.step_count = 0
        self.time_ms = 0.0
        self.next_flow_id = 0
        self.done = False
        self.dropped_flows = 0
        self.completed_flows = 0
        self.total_routed_mb = 0.0
        self.total_dropped_mb = 0.0
        self.total_latency_ms = 0.0
        self.total_deadline_misses = 0
        self.last_reward = 0.0
        self.last_metrics = {}
        self._completion_events = []
        self._invalidate_action_cache()
        self.flow_queue.clear()
        for link in self.links.values():
            link.queue_mb = 0.0
            link.bytes_served_mb = 0.0
            link.bytes_dropped_mb = 0.0
        for _ in range(self.initial_flows):
            self.flow_queue.append(self._new_flow())
        self._select_current_flow()
        info = self._get_info()
        return self._get_state(), info

    def step(self, action: int):
        if self.done:
            raise RuntimeError("episode has terminated; call reset() before step()")
        action = int(action)
        if action < 0 or action >= self.action_dim:
            raise ValueError(f"action must be in [0, {self.action_dim - 1}]")

        flow_before = self.current_flow
        metrics = self.estimate_action_metrics(action)
        routed = bool(metrics["feasible"])
        if routed:
            self._reserve_path(metrics["path_link_ids"], flow_before.size_mb)
            self.total_routed_mb += flow_before.size_mb
            # Completion is an observable event for aggregate metrics; fluid
            # link queues are still the source of congestion in future steps.
            completion_time = self.time_ms + float(metrics["latency_ms"])
            self._completion_events.append((completion_time, flow_before.flow_id, flow_before.size_mb))
            self.total_latency_ms += float(metrics["latency_ms"])
            self.total_deadline_misses += int(metrics["deadline_missed"])
        else:
            self.dropped_flows += 1
            self.total_dropped_mb += flow_before.size_mb
            for link_id in metrics["path_link_ids"]:
                self.links[link_id].bytes_dropped_mb += flow_before.size_mb

        if self.flow_queue and self.flow_queue[0].flow_id == flow_before.flow_id:
            self.flow_queue.popleft()
        else:
            self._remove_flow(flow_before.flow_id)

        self._advance_time()
        self._generate_arrivals()
        self.step_count += 1
        self._mark_completions()
        terminated = self.step_count >= self.episode_length
        idle_slots = 0
        if not terminated:
            if not self.flow_queue:
                idle_slots = self._wait_for_arrival()
            self._select_current_flow()
            next_state = self._get_state()
        else:
            self.done = True
            next_state = self._zero_state()

        reward = -float(metrics["cost"])
        self.last_reward = reward
        self.last_metrics = dict(metrics)
        self.last_metrics.update(
            {
                "action": action,
                "action_name": self.action_names[action],
                "flow_id": flow_before.flow_id,
                "flow": asdict(flow_before),
                "routed": routed,
                "dropped": not routed,
                "queue_length": len(self.flow_queue),
                "time_ms": float(self.time_ms),
                "episode_step": int(self.step_count),
                "idle_slots_before_next_flow": int(idle_slots),
            }
        )
        return next_state, reward, terminated, self._get_info(self.last_metrics)

    def step_gymnasium(self, action: int):
        """Gymnasium-style adapter returning terminated and truncated separately."""

        state, reward, terminated, info = self.step(action)
        return state, reward, bool(terminated), False, info

    # ------------------------------------------------------------------
    # Path enumeration and metrics
    # ------------------------------------------------------------------
    def _enumerate_paths(self, src: str, dst: str) -> List[Tuple[str, ...]]:
        if src not in self.nodes or dst not in self.nodes:
            return []
        paths: List[Tuple[str, ...]] = []
        shortest_hops = self._shortest_hops(src, dst)
        if shortest_hops is None:
            return []
        allowed_hops = min(self.max_path_hops, shortest_hops + self.path_extra_hops)

        def visit(node: str, path: List[str], seen: set[str]) -> None:
            if len(paths) >= self.max_paths_per_pair:
                return
            if node == dst:
                paths.append(tuple(path))
                return
            if len(path) - 1 >= allowed_hops:
                return
            neighbors = sorted(self.adjacency.get(node, []), key=lambda item: item[0])
            for neighbor, _ in neighbors:
                if neighbor in seen:
                    continue
                # Gateways are endpoint nodes for North-South traffic, never
                # transit nodes. Excluding them here prevents an East-West
                # flow from taking an artificial host -> gateway -> host
                # detour and keeps path candidates physically meaningful.
                if neighbor in self.gateway_nodes and neighbor != dst:
                    continue
                if node in self.gateway_nodes and node != src:
                    continue
                seen.add(neighbor)
                path.append(neighbor)
                visit(neighbor, path, seen)
                path.pop()
                seen.remove(neighbor)

        visit(src, [src], {src})
        if not paths:
            return []
        paths.sort(key=lambda path: (len(path), self._path_propagation_ms(path), path))
        return paths[: self.max_paths_per_pair]

    def _shortest_hops(self, src: str, dst: str) -> Optional[int]:
        """Breadth-first hop distance while treating gateways as endpoints."""

        if src not in self.nodes or dst not in self.nodes:
            return None
        queue: Deque[Tuple[str, int]] = deque([(src, 0)])
        seen = {src}
        while queue:
            node, distance = queue.popleft()
            if node == dst:
                return distance
            for neighbor, _ in self.adjacency.get(node, []):
                if neighbor in seen:
                    continue
                if neighbor in self.gateway_nodes and neighbor != dst:
                    continue
                if node in self.gateway_nodes and node != src:
                    continue
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
        return None

    def candidate_paths(self, flow: Optional[Flow] = None) -> List[Tuple[str, ...]]:
        """Return simple candidate node paths for the current or given flow."""

        flow = flow or self.current_flow
        return self._enumerate_paths(flow.src, flow.dst)

    def _path_link_ids(self, path: Sequence[str]) -> List[str]:
        link_ids: List[str] = []
        for u, v in zip(path[:-1], path[1:]):
            matches = [link_id for neighbor, link_id in self.adjacency[u] if neighbor == v]
            if not matches:
                return []
            link_ids.append(matches[0])
        return link_ids

    def _path_propagation_ms(self, path: Sequence[str]) -> float:
        return float(sum(self.links[link_id].latency_ms for link_id in self._path_link_ids(path)))

    def _core_hops(self, path: Sequence[str]) -> int:
        return int(sum(1 for node_id in path if self.nodes[node_id].role in {"core", "spine"}))

    def _link_queue_utilization(self, link: Link, extra_mb: float = 0.0) -> float:
        window_seconds = max(self.queue_window_ms / 1000.0, self.slot_seconds)
        capacity_window_mb = max(link.capacity_mbps * window_seconds / 8.0, 1e-9)
        return max(0.0, (link.queue_mb + extra_mb) / capacity_window_mb)

    def _select_action_paths(self, flow: Flow) -> List[Tuple[str, ...]]:
        """Choose a small, stable and physically distinct path action set.

        The previous action space contained four ranking heuristics which
        frequently resolved to the same path.  DQN now acts on real paths:
        up to three diverse shortest paths and, when available, one longer
        detour.  This exposes the latency/congestion trade-off directly.
        """

        paths = self._enumerate_paths(flow.src, flow.dst)
        if len(paths) <= self.action_dim:
            return paths
        shortest_hops = min(len(path) - 1 for path in paths)
        shortest = [path for path in paths if len(path) - 1 == shortest_hops]
        detours = [path for path in paths if len(path) - 1 > shortest_hops]
        all_link_sets = [set(self._path_link_ids(path)) for path in paths]
        common_links = set.intersection(*all_link_sets) if all_link_sets else set()

        selected: List[Tuple[str, ...]] = [shortest[0]]

        def variable_links(path: Sequence[str]) -> set[str]:
            return set(self._path_link_ids(path)) - common_links

        def take_most_diverse(candidates: Sequence[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
            candidates = [path for path in candidates if path not in selected]
            if not candidates:
                return None
            selected_sets = [variable_links(path) for path in selected]

            def key(path: Tuple[str, ...]):
                links = variable_links(path)
                new_links = len(links - set().union(*selected_sets))
                min_difference = min(len(links.symmetric_difference(other)) for other in selected_sets)
                return (-new_links, -min_difference, len(path), path)

            return min(candidates, key=key)

        shortest_slots = self.action_dim - (1 if detours and self.action_dim > 1 else 0)
        while len(selected) < shortest_slots:
            candidate = take_most_diverse(shortest)
            if candidate is None:
                break
            selected.append(candidate)

        if detours and len(selected) < self.action_dim:
            minimum_detour_hops = min(len(path) for path in detours)
            nearest_detours = [path for path in detours if len(path) == minimum_detour_hops]
            candidate = take_most_diverse(nearest_detours)
            if candidate is not None:
                selected.append(candidate)

        while len(selected) < self.action_dim:
            candidate = take_most_diverse(paths)
            if candidate is None:
                break
            selected.append(candidate)
        return selected

    def action_candidate_paths(self, flow: Optional[Flow] = None) -> List[Tuple[str, ...]]:
        """Return the physical paths addressed by the current action indices."""

        return self._select_action_paths(flow or self.current_flow)

    def _path_metrics(
        self,
        path: Sequence[str],
        flow: Flow,
        common_link_ids: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        link_ids = self._path_link_ids(path)
        if not link_ids:
            return {
                "path": list(path),
                "path_link_ids": [],
                "hops": max(0, len(path) - 1),
                "core_hops": self._core_hops(path),
                "propagation_ms": float("inf"),
                "serialization_ms": float("inf"),
                "queue_delay_ms": float("inf"),
                "latency_ms": float("inf"),
                "bottleneck_capacity_mbps": 0.0,
                "residual_bottleneck_ratio": 0.0,
                "max_link_utilization": float("inf"),
                "mean_link_utilization": float("inf"),
                "controllable_queue_delay_ms": float("inf"),
                "shared_queue_delay_ms": float("inf"),
                "controllable_serialization_ms": float("inf"),
                "routing_latency_ms": float("inf"),
                "controllable_max_link_utilization": float("inf"),
                "controllable_mean_link_utilization": float("inf"),
                "controllable_residual_bottleneck_ratio": 0.0,
                "feasible": False,
            }
        links = [self.links[link_id] for link_id in link_ids]
        utilizations = [self._link_queue_utilization(link, flow.size_mb) for link in links]
        bottleneck = min(link.capacity_mbps for link in links)
        propagation_ms = sum(link.latency_ms for link in links)
        serialization_ms = flow.size_mb * 8.0 * 1000.0 / max(bottleneck, 1e-9)
        # Queueing delay is additive across hops.  This intentionally makes a
        # congested shared core visible to the policy.
        queue_delay_ms = sum(
            (link.queue_mb * 8.0 * 1000.0 / max(link.capacity_mbps, 1e-9))
            for link in links
        )
        waiting_ms = max(0.0, self.time_ms - flow.created_time_ms)
        latency_ms = waiting_ms + propagation_ms + serialization_ms + queue_delay_ms
        max_utilization = max(utilizations)
        mean_utilization = sum(utilizations) / len(utilizations)
        residual = min(max(0.0, 1.0 - value) for value in utilizations)
        common = common_link_ids or set()
        controllable_links = [
            self.links[link_id] for link_id in link_ids if link_id not in common
        ]
        controllable_queue_delay_ms = sum(
            link.queue_mb * 8.0 * 1000.0 / max(link.capacity_mbps, 1e-9)
            for link in controllable_links
        )
        shared_queue_delay_ms = max(0.0, queue_delay_ms - controllable_queue_delay_ms)
        if controllable_links:
            controllable_utilizations = [
                self._link_queue_utilization(link, flow.size_mb)
                for link in controllable_links
            ]
            controllable_bottleneck = min(link.capacity_mbps for link in controllable_links)
            controllable_serialization_ms = (
                flow.size_mb * 8.0 * 1000.0 / max(controllable_bottleneck, 1e-9)
            )
            controllable_max_utilization = max(controllable_utilizations)
            controllable_mean_utilization = sum(controllable_utilizations) / len(
                controllable_utilizations
            )
            controllable_residual = min(
                max(0.0, 1.0 - value) for value in controllable_utilizations
            )
        else:
            controllable_serialization_ms = 0.0
            controllable_max_utilization = 0.0
            controllable_mean_utilization = 0.0
            controllable_residual = 1.0
        routing_latency_ms = (
            propagation_ms + controllable_serialization_ms + controllable_queue_delay_ms
        )
        feasible = max_utilization <= self.max_link_utilization
        return {
            "path": list(path),
            "path_link_ids": link_ids,
            "hops": int(len(link_ids)),
            "core_hops": self._core_hops(path),
            "propagation_ms": float(propagation_ms),
            "serialization_ms": float(serialization_ms),
            "queue_delay_ms": float(queue_delay_ms),
            "waiting_ms": float(waiting_ms),
            "latency_ms": float(latency_ms),
            "bottleneck_capacity_mbps": float(bottleneck),
            "residual_bottleneck_ratio": float(residual),
            "max_link_utilization": float(max_utilization),
            "mean_link_utilization": float(mean_utilization),
            "controllable_queue_delay_ms": float(controllable_queue_delay_ms),
            "shared_queue_delay_ms": float(shared_queue_delay_ms),
            "controllable_serialization_ms": float(controllable_serialization_ms),
            "routing_latency_ms": float(routing_latency_ms),
            "controllable_max_link_utilization": float(controllable_max_utilization),
            "controllable_mean_link_utilization": float(controllable_mean_utilization),
            "controllable_residual_bottleneck_ratio": float(controllable_residual),
            "feasible": bool(feasible),
        }

    def _projected_fabric_imbalance(self, path_link_ids: Sequence[str], size_mb: float) -> float:
        selected = set(path_link_ids)
        values: List[float] = []
        for link_id, link in self.links.items():
            if self.nodes[link.u].role == "host" or self.nodes[link.v].role == "host":
                continue
            values.append(
                self._link_queue_utilization(
                    link, float(size_mb) if link_id in selected else 0.0
                )
            )
        if not values:
            return 0.0
        mean = sum(values) / len(values)
        if mean <= 1e-9:
            return 0.0
        return float(min(1.0, (max(values) - min(values)) / (2.0 * mean)))

    def _build_action_metrics(self, flow: Flow) -> List[Dict[str, Any]]:
        all_paths = self._enumerate_paths(flow.src, flow.dst)
        action_paths = self._select_action_paths(flow)
        link_sets = [set(self._path_link_ids(path)) for path in all_paths]
        common_links = set.intersection(*link_sets) if link_sets else set()
        path_metrics = [
            self._path_metrics(path, flow, common_link_ids=common_links)
            for path in action_paths
        ]
        minimum_hops = min((item["hops"] for item in path_metrics), default=0)
        results: List[Dict[str, Any]] = []
        for action in range(self.action_dim):
            if action >= len(path_metrics):
                selected = self._path_metrics((), flow, common_link_ids=common_links)
            else:
                selected = path_metrics[action]
            latency = float(selected["latency_ms"])
            deadline_missed = latency > flow.deadline_ms
            queue_overflow = len(self.flow_queue) >= self.max_queue_length
            hop_reference = max(1.0, float(self.max_path_hops))
            normalized_size = flow.size_mb / self.flow_size_reference_mb
            routing_latency = float(selected["routing_latency_ms"])
            routing_ratio = (
                min(4.0, routing_latency / max(flow.deadline_ms, 1.0))
                if math.isfinite(routing_latency)
                else 4.0
            )
            unavoidable_latency = float(selected.get("waiting_ms", 0.0)) + float(
                selected.get("shared_queue_delay_ms", 0.0)
            )
            remaining_budget = max(1.0, flow.deadline_ms - unavoidable_latency)
            deadline_excess = (
                max(0.0, routing_latency / remaining_budget - 1.0)
                if math.isfinite(routing_latency)
                else 2.0
            )
            utilization = float(selected["controllable_max_link_utilization"])
            utilization_ratio = (
                min(2.0, utilization / max(self.max_link_utilization, 1e-9))
                if math.isfinite(utilization)
                else 2.0
            )
            hop_excess = max(0.0, selected["hops"] - minimum_hops) / hop_reference
            projected_imbalance = self._projected_fabric_imbalance(
                selected["path_link_ids"], flow.size_mb
            )
            if flow.flow_type == "mice":
                latency_weight = self.mice_latency_weight
                congestion_weight = self.mice_congestion_weight
                hop_weight = self.mice_hop_penalty
            else:
                latency_weight = self.elephant_latency_weight
                congestion_weight = self.elephant_congestion_weight
                hop_weight = self.elephant_hop_penalty
            cost = (
                latency_weight * routing_ratio
                + congestion_weight * utilization_ratio
                + hop_weight * hop_excess
                + self.deadline_penalty * min(2.0, deadline_excess)
                + self.drop_penalty * float(not selected["feasible"])
                + self.imbalance_penalty * projected_imbalance
            )
            results.append(
                {
                    **selected,
                    "action": action,
                    "action_name": self.action_names[action],
                    "flow_type": flow.flow_type,
                    "direction": flow.direction,
                    "size_mb": float(flow.size_mb),
                    "deadline_ms": float(flow.deadline_ms),
                    "deadline_missed": bool(deadline_missed),
                    "deadline_excess_ratio": float(min(2.0, deadline_excess)),
                    "queue_overflow": bool(queue_overflow),
                    "normalized_size": float(min(1.0, max(0.0, normalized_size))),
                    "projected_fabric_imbalance": float(projected_imbalance),
                    "cost": float(cost if math.isfinite(cost) else 10.0),
                }
            )
        return results

    def estimate_action_metrics(self, action: int, flow: Optional[Flow] = None) -> Dict[str, Any]:
        """Return predicted latency/load/cost for routing ``flow`` with ``action``."""

        action = int(action)
        if action < 0 or action >= self.action_dim:
            raise ValueError(f"action must be in [0, {self.action_dim - 1}]")
        return dict(self.action_metrics(flow=flow)[action])

    def action_metrics(self, flow: Optional[Flow] = None) -> List[Dict[str, Any]]:
        """Return ``estimate_action_metrics`` for every action."""

        selected_flow = flow or self.current_flow
        if flow is None or selected_flow is self.current_flow:
            key = (self.step_count, selected_flow.flow_id, self.time_ms)
            if key != self._action_metrics_cache_key:
                self._action_metrics_cache = self._build_action_metrics(selected_flow)
                self._action_metrics_cache_key = key
            return [dict(item) for item in self._action_metrics_cache]
        return self._build_action_metrics(selected_flow)

    def get_action_mask(self, flow: Optional[Flow] = None):
        metrics = self.action_metrics(flow=flow)
        exists = [bool(item["path_link_ids"]) for item in metrics]
        mask = [present and bool(item["feasible"]) for present, item in zip(exists, metrics)]
        if not any(mask):
            mask = exists
        if not any(mask):
            mask = [True] + [False] * (self.action_dim - 1)
        return self._array(mask, dtype="bool")

    @property
    def action_mask(self):
        return self.get_action_mask()

    # ------------------------------------------------------------------
    # State and resource updates
    # ------------------------------------------------------------------
    def _invalidate_action_cache(self) -> None:
        self._action_metrics_cache_key = None
        self._action_metrics_cache = []

    def _reserve_path(self, link_ids: Iterable[str], size_mb: float) -> None:
        for link_id in link_ids:
            self.links[link_id].queue_mb += float(size_mb)
        self._invalidate_action_cache()

    def _advance_time(self) -> None:
        self.time_ms += self.slot_ms
        for link in self.links.values():
            service_mb = link.capacity_mbps * self.slot_seconds / 8.0 * self.service_efficiency
            served = min(link.queue_mb, service_mb)
            link.queue_mb = max(0.0, link.queue_mb - service_mb)
            link.bytes_served_mb += served
        for flow in list(self.flow_queue):
            flow.waiting_ms = max(0.0, self.time_ms - flow.created_time_ms)
        self._invalidate_action_cache()

    def _generate_arrivals(self) -> None:
        for _ in range(self._poisson(self.flow_arrival_rate)):
            if len(self.flow_queue) >= self.max_queue_length:
                break
            self.flow_queue.append(self._new_flow())

    def _wait_for_arrival(self) -> int:
        """Advance idle slots until the configured arrival process emits a flow."""

        if self.flow_arrival_rate <= 0.0:
            # A deterministic no-arrival setup is useful in unit tests.  Keep
            # the decision API usable without pretending this is Poisson load.
            self.flow_queue.append(self._new_flow())
            return 0
        idle_slots = 0
        while not self.flow_queue:
            self._advance_time()
            self._generate_arrivals()
            self._mark_completions()
            idle_slots += 1
        return idle_slots

    def _mark_completions(self) -> None:
        if not self._completion_events:
            return
        remaining: List[Tuple[float, int, float]] = []
        for completion_time, flow_id, size_mb in self._completion_events:
            if completion_time <= self.time_ms:
                self.completed_flows += 1
            else:
                remaining.append((completion_time, flow_id, size_mb))
        self._completion_events = remaining

    def _remove_flow(self, flow_id: int) -> None:
        self.flow_queue = deque(flow for flow in self.flow_queue if flow.flow_id != flow_id)
        self.pending_flows = self.flow_queue

    def _select_current_flow(self) -> None:
        if not self.flow_queue:
            self.flow_queue.append(self._new_flow())
        # Earliest deadline slack gives mice flows the low-latency service they
        # need while still allowing old elephant flows to become urgent.
        selected = min(
            self.flow_queue,
            key=lambda flow: (
                flow.deadline_ms - max(0.0, self.time_ms - flow.created_time_ms),
                flow.created_time_ms,
                flow.flow_id,
            ),
        )
        self.current_flow = selected
        self.current_task = selected
        self._invalidate_action_cache()

    def _load_imbalance(self) -> float:
        utilizations = [self._link_queue_utilization(link) for link in self.links.values()]
        if not utilizations:
            return 0.0
        mean = sum(utilizations) / len(utilizations)
        if mean <= 1e-9:
            return 0.0
        return float(min(1.0, (max(utilizations) - min(utilizations)) / max(mean, 1e-9) / 2.0))

    def _array(self, values: Sequence[Any], dtype: str = "float32"):
        if np is not None:
            return np.asarray(values, dtype=dtype)
        return list(values)

    def _zero_state(self):
        return self._array([0.0] * self.state_dim)

    def _get_state(self):
        flow = self.current_flow
        flow_size = min(1.0, max(0.0, flow.size_mb / self.flow_size_reference_mb))
        waiting = min(1.0, max(0.0, (self.time_ms - flow.created_time_ms) / max(self.max_wait_ms, 1.0)))
        deadline = min(1.0, max(0.0, flow.deadline_ms / max(self.max_wait_ms, 1.0)))
        slack = min(1.0, max(0.0, (flow.deadline_ms - max(0.0, self.time_ms - flow.created_time_ms)) / max(self.max_wait_ms, 1.0)))
        flow_features = [
            flow_size,
            min(1.0, max(0.0, flow.remaining_mb / self.flow_size_reference_mb)),
            deadline,
            waiting,
            slack,
            1.0 if flow.flow_type == "elephant" else 0.0,
            1.0 if flow.flow_type == "mice" else 0.0,
            1.0 if flow.direction == "east_west" else 0.0,
            1.0 if flow.direction == "north_south" else 0.0,
            min(1.0, len(self.flow_queue) / max(1, self.max_queue_length)),
        ]

        utilizations = [self._link_queue_utilization(link) for link in self.links.values()]
        if utilizations:
            ordered = sorted(utilizations)
            mean_util = sum(utilizations) / len(utilizations)
            max_util = max(utilizations)
            percentile = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
            overloaded = sum(1 for value in utilizations if value > 1.0) / len(utilizations)
            queue_norm = sum(link.queue_mb for link in self.links.values()) / max(
                1.0, sum(link.capacity_mbps * self.queue_window_ms / 1000.0 / 8.0 for link in self.links.values())
            )
        else:
            mean_util = max_util = percentile = overloaded = queue_norm = 0.0
        global_features = [
            min(1.0, mean_util),
            min(1.0, max_util),
            min(1.0, percentile),
            min(1.0, overloaded),
            min(1.0, queue_norm),
            min(1.0, self._load_imbalance()),
            min(1.0, self.dropped_flows / max(1, self.step_count + 1)),
            min(1.0, self.completed_flows / max(1, self.step_count + 1)),
        ]
        link_summary = sorted((min(1.0, value) for value in utilizations), reverse=True)
        link_summary.extend([0.0] * max(0, self.state_link_summary_count - len(link_summary)))
        link_summary = link_summary[: self.state_link_summary_count]

        previews: List[float] = []
        action_metrics = self.action_metrics()
        valid_metrics = [item for item in action_metrics if item["path_link_ids"]]
        valid_costs = [float(item["cost"]) for item in valid_metrics]
        minimum_cost = min(valid_costs, default=0.0)
        cost_range = max(valid_costs, default=minimum_cost) - minimum_cost
        minimum_hops = min((int(item["hops"]) for item in valid_metrics), default=0)
        for metrics in action_metrics:
            routing_latency = float(metrics["routing_latency_ms"])
            controllable_utilization = float(
                metrics["controllable_max_link_utilization"]
            )
            controllable_queue = float(metrics["controllable_queue_delay_ms"])
            relative_cost = (
                (float(metrics["cost"]) - minimum_cost) / cost_range
                if cost_range > 1e-9 and metrics["path_link_ids"]
                else 0.0
            )
            preview = [
                min(1.0, max(0.0, routing_latency / max(flow.deadline_ms, 1.0) / 2.0))
                if math.isfinite(routing_latency)
                else 1.0,
                min(1.0, metrics["hops"] / max(1, self.max_path_hops)),
                min(
                    1.0,
                    max(0.0, metrics["controllable_residual_bottleneck_ratio"]),
                ),
                min(
                    1.0,
                    max(
                        0.0,
                        controllable_utilization / max(self.max_link_utilization, 1e-9),
                    ),
                )
                if math.isfinite(controllable_utilization)
                else 1.0,
                min(1.0, max(0.0, controllable_queue / max(flow.deadline_ms, 1.0) / 2.0))
                if math.isfinite(controllable_queue)
                else 1.0,
                1.0 if metrics["feasible"] and metrics["path_link_ids"] else 0.0,
                min(1.0, max(0.0, relative_cost)),
                min(
                    1.0,
                    max(0.0, metrics["hops"] - minimum_hops)
                    / max(1, self.path_extra_hops),
                ),
            ]
            previews.extend(preview)
        values = flow_features + global_features + link_summary + previews
        values = [min(1.0, max(0.0, float(value))) if math.isfinite(float(value)) else 1.0 for value in values]
        return self._array(values)

    def _get_info(self, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        current_metrics = self.estimate_action_metrics(0) if self.current_flow else {}
        info: Dict[str, Any] = {
            "topology": self.topology_name,
            "num_nodes": len(self.nodes),
            "num_links": len(self.links),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "flow_id": int(self.current_flow.flow_id),
            "flow": asdict(self.current_flow),
            "flow_type": self.current_flow.flow_type,
            "direction": self.current_flow.direction,
            "queue_length": len(self.flow_queue),
            "time_ms": float(self.time_ms),
            "episode_step": int(self.step_count),
            "completed_flows": int(self.completed_flows),
            "dropped_flows": int(self.dropped_flows),
            "total_routed_mb": float(self.total_routed_mb),
            "total_dropped_mb": float(self.total_dropped_mb),
            "mean_link_utilization": float(self._mean_link_utilization()),
            "max_link_utilization": float(self._max_link_utilization()),
            "load_imbalance": float(self._load_imbalance()),
            "queue_lengths": self._array([link.queue_mb for link in self.links.values()]),
            "current_action_preview": current_metrics,
        }
        if extra:
            info.update(dict(extra))
        return info

    def _mean_link_utilization(self) -> float:
        values = [self._link_queue_utilization(link) for link in self.links.values()]
        return float(sum(values) / len(values)) if values else 0.0

    def _max_link_utilization(self) -> float:
        return float(max((self._link_queue_utilization(link) for link in self.links.values()), default=0.0))

    @property
    def link_utilization(self):
        values = [self._link_queue_utilization(link) for link in self.links.values()]
        return self._array(values)

    @property
    def queue_lengths(self):
        return self._array([link.queue_mb for link in self.links.values()])

    @property
    def metrics(self) -> Dict[str, Any]:
        """Episode-level counters, useful for evaluation scripts."""

        return {
            "steps": int(self.step_count),
            "completed_flows": int(self.completed_flows),
            "dropped_flows": int(self.dropped_flows),
            "total_routed_mb": float(self.total_routed_mb),
            "total_dropped_mb": float(self.total_dropped_mb),
            "mean_link_utilization": self._mean_link_utilization(),
            "max_link_utilization": self._max_link_utilization(),
            "load_imbalance": self._load_imbalance(),
            "deadline_miss_count": int(self.total_deadline_misses),
        }

    def render(self) -> str:
        """Return a compact text snapshot (no GUI dependency)."""

        return (
            f"step={self.step_count}/{self.episode_length} "
            f"flow={self.current_flow.flow_id} "
            f"{self.current_flow.flow_type}/{self.current_flow.direction} "
            f"queue={len(self.flow_queue)} "
            f"mean_util={self._mean_link_utilization():.3f} "
            f"max_util={self._max_link_utilization():.3f}"
        )


# Compatibility aliases make it easy to reuse generic experiment runners.
DataCenterNetworkEnv = NetworkLoadBalancingEnv
DatacenterNetworkEnv = NetworkLoadBalancingEnv
FatTreeNetworkEnv = NetworkLoadBalancingEnv
NetworkEnvironment = NetworkLoadBalancingEnv


__all__ = [
    "ACTION_NAMES",
    "FLOW_TYPES",
    "TRAFFIC_DIRECTIONS",
    "Node",
    "Link",
    "Flow",
    "NetworkLoadBalancingEnv",
    "DataCenterNetworkEnv",
    "DatacenterNetworkEnv",
    "FatTreeNetworkEnv",
    "NetworkEnvironment",
]
