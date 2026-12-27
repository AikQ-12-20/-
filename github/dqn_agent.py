"""Double/Dueling DQN used by the network-routing experiments.

The implementation is intentionally self-contained: the simulator can be
studied without a framework wrapper, while this module supplies the actual
deep reinforcement-learning controller used by ``run_experiment.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    """Small MLP with an optional dueling value/advantage head."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256, 128),
        dueling: bool = True,
    ) -> None:
        super().__init__()
        if state_dim <= 0 or action_dim <= 0:
            raise ValueError("state_dim and action_dim must be positive")
        sizes = [int(state_dim), *(int(size) for size in hidden_sizes)]
        if any(size <= 0 for size in sizes):
            raise ValueError("all network dimensions must be positive")

        layers: list[nn.Module] = []
        for input_size, output_size in zip(sizes[:-1], sizes[1:]):
            layers.extend((nn.Linear(input_size, output_size), nn.ReLU()))
        self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
        feature_dim = sizes[-1]
        self.dueling = bool(dueling)
        if self.dueling:
            self.value_head = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, 1),
            )
            self.advantage_head = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, int(action_dim)),
            )
        else:
            self.q_head = nn.Linear(feature_dim, int(action_dim))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        features = self.encoder(states)
        if not self.dueling:
            return self.q_head(features)
        values = self.value_head(features)
        advantages = self.advantage_head(features)
        return values + advantages - advantages.mean(dim=1, keepdim=True)


@dataclass(frozen=True)
class LearnStats:
    """One optimizer update, returned for training diagnostics."""

    loss: float
    mean_q: float
    mean_target: float


class ReplayBuffer:
    """Fixed-size NumPy replay buffer with deterministic sampling."""

    def __init__(
        self, capacity: int, state_dim: int, seed: int = 0, action_dim: int = 0
    ) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        if self.capacity <= 0 or self.state_dim <= 0:
            raise ValueError("capacity and state_dim must be positive")
        self.states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.next_states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.empty(self.capacity, dtype=np.float32)
        self.action_dim = max(0, int(action_dim))
        self.next_action_masks = (
            np.ones((self.capacity, self.action_dim), dtype=np.bool_)
            if self.action_dim
            else None
        )
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(int(seed))

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_action_mask: Optional[np.ndarray] = None,
    ) -> None:
        state_array = np.asarray(state, dtype=np.float32).reshape(-1)
        next_array = np.asarray(next_state, dtype=np.float32).reshape(-1)
        if state_array.size != self.state_dim or next_array.size != self.state_dim:
            raise ValueError(
                f"transition state size must be {self.state_dim}, got "
                f"{state_array.size} and {next_array.size}"
            )
        index = self.position
        self.states[index] = state_array
        self.actions[index] = int(action)
        self.rewards[index] = float(reward)
        self.next_states[index] = next_array
        self.dones[index] = float(bool(done))
        if self.next_action_masks is not None:
            if next_action_mask is None:
                self.next_action_masks[index] = True
            else:
                mask = np.asarray(next_action_mask, dtype=bool).reshape(-1)
                if mask.size != self.action_dim:
                    raise ValueError(
                        f"next action mask size must be {self.action_dim}, got {mask.size}"
                    )
                if not mask.any():
                    mask = np.ones(self.action_dim, dtype=bool)
                self.next_action_masks[index] = mask
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size < batch_size:
            raise ValueError("not enough replay samples")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        batch = (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )
        if self.next_action_masks is not None:
            return (*batch, self.next_action_masks[indices])
        return batch

    def __len__(self) -> int:
        return self.size


class DQNAgent:
    """Double DQN controller with replay and a stable target network."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Optional[Mapping[str, Any]] = None,
        seed: int = 0,
    ) -> None:
        config = dict(config or {})
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(config.get("gamma", 0.99))
        self.batch_size = int(config.get("batch_size", 64))
        self.target_update_steps = max(1, int(config.get("target_update_steps", 250)))
        self.target_tau = float(config.get("target_tau", 0.005))
        self.double_dqn = bool(config.get("double_dqn", True))
        self.gradient_clip = float(config.get("gradient_clip", 5.0))
        self.reward_scale = float(config.get("reward_scale", 0.1))
        self.learn_every = max(1, int(config.get("learn_every", 1)))
        self.warmup_steps = max(
            self.batch_size,
            int(config.get("warmup_steps", self.batch_size * 2)),
        )
        self.epsilon_start = float(config.get("epsilon_start", 1.0))
        self.epsilon_end = float(config.get("epsilon_end", 0.05))
        self.epsilon_decay_steps = max(1, int(config.get("epsilon_decay_steps", 15000)))
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= self.target_tau <= 1.0:
            raise ValueError("target_tau must be in [0, 1]")
        if not np.isfinite(self.reward_scale) or self.reward_scale <= 0.0:
            raise ValueError("reward_scale must be finite and positive")
        self.rng = np.random.default_rng(int(seed))

        torch.set_num_threads(max(1, int(config.get("torch_threads", 1))))
        try:
            torch.set_num_interop_threads(
                max(1, int(config.get("torch_interop_threads", 1)))
            )
        except RuntimeError:
            # PyTorch only permits changing this before parallel work starts.
            pass
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        requested_device = str(config.get("device", "cpu"))
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device)
        hidden_sizes = tuple(int(size) for size in config.get("hidden_sizes", (256, 256, 128)))
        dueling = bool(config.get("dueling", True))
        self.q_network = QNetwork(self.state_dim, self.action_dim, hidden_sizes, dueling).to(self.device)
        self.target_network = QNetwork(self.state_dim, self.action_dim, hidden_sizes, dueling).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        self.target_network.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=float(config.get("learning_rate", 3e-4)),
        )
        self.replay_buffer = ReplayBuffer(
            int(config.get("replay_capacity", 50000)),
            self.state_dim,
            seed=int(seed) + 17,
            action_dim=self.action_dim,
        )
        self.environment_steps = 0
        self.learning_steps = 0

    def epsilon(self, step: Optional[int] = None) -> float:
        """Linearly decay exploration from ``epsilon_start`` to ``epsilon_end``."""

        current = self.environment_steps if step is None else max(0, int(step))
        fraction = min(float(current) / self.epsilon_decay_steps, 1.0)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def select_action(
        self,
        state: np.ndarray,
        epsilon: Optional[float] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> int:
        """Select an epsilon-greedy action, respecting an optional boolean mask."""

        exploration = self.epsilon() if epsilon is None else float(epsilon)
        valid = np.arange(self.action_dim, dtype=np.int64)
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=bool).reshape(-1)
            if mask.size != self.action_dim:
                raise ValueError(f"action mask size must be {self.action_dim}")
            masked = np.flatnonzero(mask)
            if masked.size:
                valid = masked
        if self.rng.random() < max(0.0, min(1.0, exploration)):
            return int(self.rng.choice(valid))

        state_tensor = torch.as_tensor(
            np.asarray(state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, -1)
        with torch.no_grad():
            q_values = self.q_network(state_tensor).squeeze(0)
            if valid.size != self.action_dim:
                invalid_mask = torch.ones(self.action_dim, dtype=torch.bool, device=self.device)
                invalid_mask[torch.as_tensor(valid, dtype=torch.long, device=self.device)] = False
                q_values = q_values.masked_fill(invalid_mask, -torch.inf)
        return int(torch.argmax(q_values).item())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_action_mask: Optional[np.ndarray] = None,
    ) -> None:
        # The simulator's undiscounted costs are commonly in the 1--20 range.
        # Scaling preserves their ordering while keeping discounted Q targets
        # in the well-conditioned part of the Huber loss.
        self.replay_buffer.add(
            state,
            action,
            float(reward) * self.reward_scale,
            next_state,
            done,
            next_action_mask,
        )
        self.environment_steps += 1

    def learn(self) -> Optional[LearnStats]:
        """Run one optimizer update when replay warm-up is complete."""

        if len(self.replay_buffer) < self.warmup_steps:
            return None
        if self.environment_steps % self.learn_every:
            return None
        sample = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = sample[:5]
        next_action_masks = sample[5] if len(sample) > 5 else None
        states_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_tensor = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_tensor = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        current_q = self.q_network(states_tensor).gather(1, actions_tensor).squeeze(1)
        with torch.no_grad():
            invalid_next = None
            if next_action_masks is not None:
                invalid_next = ~torch.as_tensor(
                    next_action_masks, dtype=torch.bool, device=self.device
                )
            if self.double_dqn:
                online_next_q = self.q_network(next_states_tensor)
                if invalid_next is not None:
                    online_next_q = online_next_q.masked_fill(invalid_next, -torch.inf)
                next_actions = online_next_q.argmax(dim=1, keepdim=True)
                next_q = self.target_network(next_states_tensor).gather(1, next_actions).squeeze(1)
            else:
                target_next_q = self.target_network(next_states_tensor)
                if invalid_next is not None:
                    target_next_q = target_next_q.masked_fill(invalid_next, -torch.inf)
                next_q = target_next_q.max(dim=1).values
            target_q = rewards_tensor + self.gamma * (1.0 - dones_tensor) * next_q

        loss = nn.functional.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.gradient_clip > 0.0:
            nn.utils.clip_grad_norm_(self.q_network.parameters(), self.gradient_clip)
        self.optimizer.step()

        self.learning_steps += 1
        if self.target_tau > 0.0:
            with torch.no_grad():
                for target_parameter, online_parameter in zip(
                    self.target_network.parameters(), self.q_network.parameters()
                ):
                    target_parameter.lerp_(online_parameter, self.target_tau)
        elif self.learning_steps % self.target_update_steps == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        return LearnStats(
            loss=float(loss.item()),
            mean_q=float(current_q.detach().mean().item()),
            mean_target=float(target_q.detach().mean().item()),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "environment_steps": self.environment_steps,
                "learning_steps": self.learning_steps,
            },
            path,
        )

    def load(self, path: str | Path, load_optimizer: bool = False) -> None:
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        if int(checkpoint.get("state_dim", self.state_dim)) != self.state_dim:
            raise ValueError("checkpoint state dimension does not match the environment")
        if int(checkpoint.get("action_dim", self.action_dim)) != self.action_dim:
            raise ValueError("checkpoint action dimension does not match the environment")
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint.get("target_network", checkpoint["q_network"]))
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.environment_steps = int(checkpoint.get("environment_steps", 0))
        self.learning_steps = int(checkpoint.get("learning_steps", 0))


__all__ = ["QNetwork", "LearnStats", "ReplayBuffer", "DQNAgent"]
