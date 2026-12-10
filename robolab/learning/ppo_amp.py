# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""LSGAN AMP extension of upstream RSL-RL 5 PPO.

PPO optimization, symmetry, rollout storage and Gaussian policy handling remain
upstream. The discriminator uses the legacy fork's losses, zero-centered expert
gradient penalty, observation normalization and time-scaled style reward.
"""

from __future__ import annotations

import copy
import torch
from torch import nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils import reduce_gradients_in_buckets, resolve_nn_activation


class AMPDiscriminator(nn.Module):
    def __init__(
        self, obs_dim: int, history_steps: int, hidden_dims: list[int],
        activation: str = "elu", style_reward_scale: float = 1.0, task_style_lerp: float = 0.0,
    ) -> None:
        super().__init__()
        if not hidden_dims or style_reward_scale < 0 or not 0 <= task_style_lerp <= 1:
            raise ValueError("AMP needs hidden layers, a nonnegative reward scale and blend in [0, 1].")
        self.obs_dim = obs_dim
        self.history_steps = history_steps
        self.style_reward_scale = style_reward_scale
        self.task_style_lerp = task_style_lerp
        self.normalizer = EmpiricalNormalization(obs_dim, until=100_000_000)
        layers = []
        input_dim = obs_dim * history_steps
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, hidden_dim), resolve_nn_activation(activation)])
            input_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.linear = nn.Linear(input_dim, 1)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return self.normalizer(obs.reshape(-1, self.obs_dim)).reshape(-1, self.obs_dim * self.history_steps)

    def forward(self, normalized_obs: torch.Tensor) -> torch.Tensor:
        return self.linear(self.trunk(normalized_obs))

    def gradient_penalty(self, normalized_demo: torch.Tensor) -> torch.Tensor:
        demo = normalized_demo.detach().requires_grad_(True)
        score = self(demo)
        gradient = torch.autograd.grad(score.sum(), demo, create_graph=True)[0]
        return gradient.square().sum(dim=-1).mean()


class AMPReplay:
    """Paired policy/expert ring, retaining full history windows for replay.

    Capacity is measured in environment steps, like the legacy CircularBuffer,
    rather than individual transitions. Only initialized entries are checkpointed.
    """

    def __init__(self, capacity: int, obs_shape: tuple[int, int], device: str) -> None:
        if capacity < 1:
            raise ValueError("AMP replay capacity must be positive.")
        self.policy = torch.empty((capacity, *obs_shape), device=device)
        self.demo = torch.empty_like(self.policy)
        self.capacity = capacity
        self.size = 0
        self.position = 0

    def append(self, policy: torch.Tensor, demo: torch.Tensor) -> None:
        count = policy.shape[0]
        if count > self.capacity:
            raise ValueError("AMP replay must hold at least one environment batch.")
        first = min(count, self.capacity - self.position)
        self.policy[self.position:self.position + first].copy_(policy[:first])
        self.demo[self.position:self.position + first].copy_(demo[:first])
        if first < count:
            self.policy[:count - first].copy_(policy[first:])
            self.demo[:count - first].copy_(demo[first:])
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.size:
            raise RuntimeError("AMP replay is empty; collect a rollout before updating.")
        policy_indices = torch.randint(self.size, (count,), device=self.policy.device)
        demo_indices = torch.randint(self.size, (count,), device=self.demo.device)
        return self.policy[policy_indices], self.demo[demo_indices]

    def state_dict(self) -> dict:
        return {
            "policy": self.policy[:self.size].clone(), "demo": self.demo[:self.size].clone(),
            "size": self.size, "position": self.position, "capacity": self.capacity,
        }

    def load_state_dict(self, state: dict) -> None:
        size = state["size"]
        if size > self.capacity or state["policy"].shape != (size, *self.policy.shape[1:]):
            raise ValueError("Saved AMP replay does not fit the configured replay/history dimensions.")
        if state["demo"].shape != state["policy"].shape:
            raise ValueError("Saved AMP policy and demonstration replay shapes differ.")
        self.policy[:size].copy_(state["policy"])
        self.demo[:size].copy_(state["demo"])
        self.size = size
        self.position = state["position"] if state["capacity"] == self.capacity else size % self.capacity


class PPOAMP(PPO):
    """PPO plus a separately optimized AMP discriminator, with resumable state."""

    def __init__(self, actor, critic, storage, *, amp_cfg: dict, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.amp_cfg = copy.deepcopy(amp_cfg)
        if amp_cfg["loss_type"] != "LSGAN":
            raise ValueError("This AMP plugin implements the configured LSGAN objective.")
        self.disc_groups = amp_cfg["obs_groups"]["discriminator"]
        self.demo_groups = amp_cfg["obs_groups"]["discriminator_demonstration"]
        self.discriminator = AMPDiscriminator(
            amp_cfg["disc_obs_dim"], amp_cfg["disc_obs_steps"], **amp_cfg["amp_discriminator"]
        ).to(self.device)
        self.disc_optimizer = torch.optim.Adam([
            {"params": self.discriminator.trunk.parameters(), "weight_decay": amp_cfg["disc_trunk_weight_decay"]},
            {"params": self.discriminator.linear.parameters(), "weight_decay": amp_cfg["disc_linear_weight_decay"]},
        ], lr=amp_cfg["disc_learning_rate"])
        self.disc_max_grad_norm = amp_cfg["disc_max_grad_norm"]
        self.replay = AMPReplay(
            amp_cfg["disc_obs_buffer_size"] * storage.num_envs,
            (amp_cfg["disc_obs_steps"], amp_cfg["disc_obs_dim"]), self.device,
        )

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> PPOAMP:
        groups = cfg["obs_groups"]
        shapes = []
        for name in ("discriminator", "discriminator_demonstration"):
            selected = [obs[group] for group in groups[name]]
            if not selected or any(value.ndim != 3 for value in selected):
                raise ValueError("AMP observations must be [num_envs, history_steps, features].")
            history = selected[0].shape[1]
            if any(value.shape[1] != history for value in selected):
                raise ValueError("AMP observation groups must have equal history lengths.")
            shapes.append((history, sum(value.shape[2] for value in selected)))
        if shapes[0] != shapes[1]:
            raise ValueError("AMP agent and expert observation/history dimensions must match.")
        # Upstream performs all model/storage construction, extension resolution,
        # and compilation. Supply only the additional AMP-derived constructor data.
        amp_cfg = cfg["algorithm"]["amp_cfg"]
        amp_cfg["disc_obs_steps"], amp_cfg["disc_obs_dim"] = shapes[0]
        amp_cfg["obs_groups"] = {
            name: list(groups[name]) for name in ("discriminator", "discriminator_demonstration")
        }
        amp_cfg["step_dt"] = float(env.unwrapped.step_dt)
        return PPO.construct_algorithm(obs, env, cfg, device)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        policy = torch.cat([obs[group] for group in self.disc_groups], dim=-1)
        demo = torch.cat([obs[group] for group in self.demo_groups], dim=-1)
        with torch.no_grad():
            self.disc_score = self.discriminator(self.discriminator.normalize(policy)).squeeze(-1)
            style = (1.0 - 0.25 * (self.disc_score - 1.0).square()).clamp_min(0)
            self.style_rewards = style * self.amp_cfg["step_dt"] * self.discriminator.style_reward_scale
            blend = self.discriminator.task_style_lerp
            self.rewards_lerp = blend * rewards + (1.0 - blend) * self.style_rewards
            self.replay.append(policy, demo)
        super().process_env_step(obs, self.rewards_lerp, dones, extras)

    def update(self) -> dict[str, float]:
        # No PPO fork: retain upstream optimization, symmetry, AMP/autocast and
        # storage protocols. AMP has its own optimizer, so the updates are independent.
        losses = super().update()
        num_updates = self.num_learning_epochs * self.num_mini_batches
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        totals = torch.zeros(4, device=self.device)
        for _ in range(num_updates):
            policy, demo = self.replay.sample(batch_size)
            with torch.no_grad():
                normalized_policy = self.discriminator.normalize(policy)
                normalized_demo = self.discriminator.normalize(demo)
            policy_score = self.discriminator(normalized_policy)
            demo_score = self.discriminator(normalized_demo)
            disc_loss = 0.5 * ((policy_score + 1).square().mean() + (demo_score - 1).square().mean())
            penalty = self.amp_cfg["grad_penalty_scale"] * self.discriminator.gradient_penalty(normalized_demo)
            self.disc_optimizer.zero_grad(set_to_none=True)
            (disc_loss + penalty).backward()
            if self.is_multi_gpu:
                reduce_gradients_in_buckets(
                    self.discriminator.parameters(), self.gpu_world_size, self.grad_reduce_bucket_mb
                )
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.disc_max_grad_norm)
            self.disc_optimizer.step()
            with torch.no_grad():
                self.discriminator.normalizer.update(policy.reshape(-1, self.discriminator.obs_dim))
                totals += torch.stack((disc_loss.detach(), penalty.detach(), policy_score.detach().mean(), demo_score.detach().mean()))
        for name, value in zip(("disc_loss", "disc_grad_penalty", "disc_score", "disc_demo_score"), totals / num_updates):
            losses[f"amp/{name}"] = value.item()
        return losses

    def train_mode(self) -> None:
        super().train_mode()
        self.discriminator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.discriminator.eval()

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        for value in self.discriminator.state_dict().values():
            torch.distributed.broadcast(value, src=0)

    def save(self) -> dict:
        state = super().save()
        state["amp_discriminator_state_dict"] = self.discriminator.state_dict()
        state["amp_optimizer_state_dict"] = self.disc_optimizer.state_dict()
        state["amp_replay_state_dict"] = self.replay.state_dict()
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        # A default/full resume must never silently reset discriminator, moments,
        # normalization or replay. Explicit actor-only transfer can opt out of AMP.
        load_amp = load_cfg is None or load_cfg.get("amp", load_cfg.get("optimizer", False) or load_cfg.get("iteration", False))
        keys = ("amp_discriminator_state_dict", "amp_optimizer_state_dict", "amp_replay_state_dict")
        if load_amp and any(key not in loaded_dict for key in keys):
            raise KeyError("Full AMP resume requires discriminator, optimizer and replay checkpoint states.")
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_amp:
            self.discriminator.load_state_dict(loaded_dict[keys[0]], strict=strict)
            self.disc_optimizer.load_state_dict(loaded_dict[keys[1]])
            self.replay.load_state_dict(loaded_dict[keys[2]])
        return load_iteration
