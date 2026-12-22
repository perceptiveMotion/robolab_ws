# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Legacy parkour depth encoder and soft MoE using RSL-RL 5 model protocols."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from tensordict import TensorDict

from rsl_rl.models import CNNModel
from rsl_rl.modules import EmpiricalNormalization, MLP
from rsl_rl.utils import resolve_class, resolve_nn_activation


class DepthEncoder(nn.Module):
    """The original Conv2dHeadModel architecture, including byte-depth scaling."""

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        channels: list[int],
        kernel_sizes: list[int],
        strides: list[int],
        hidden_sizes: list[int],
        output_size: int,
        paddings: list[int] | None = None,
        nonlinearity: str = "ReLU",
        use_maxpool: bool = False,
        last_activation: str | None = None,
        input_dtype: str = "uint8",
        input_range: tuple[float, float] = (0.0, 255.0),
        max_batch_size: int = 0,
    ) -> None:
        super().__init__()
        paddings = paddings if paddings is not None else [0] * len(channels)
        if not channels or not (len(channels) == len(kernel_sizes) == len(strides) == len(paddings)):
            raise ValueError("Encoder channel/kernel/stride/padding lists must have equal nonzero length.")
        if input_dtype not in ("uint8", "float32") or input_range[1] <= input_range[0]:
            raise ValueError("Depth encoder needs uint8/float32 input and an increasing input_range.")
        self.input_min = float(input_range[0])
        self.input_scale = 1.0 / float(input_range[1] - input_range[0])
        self.input_dtype = input_dtype
        if max_batch_size < 0:
            raise ValueError("Depth encoder max_batch_size must be nonnegative (0 disables chunking).")
        self.max_batch_size = max_batch_size
        layers = []
        in_channels, height, width = image_shape
        for out_channels, kernel, stride, padding in zip(channels, kernel_sizes, strides, paddings):
            conv_stride = 1 if use_maxpool else stride
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel, conv_stride, padding),
                resolve_nn_activation(nonlinearity),
            ])
            height = (height + 2 * padding - kernel) // conv_stride + 1
            width = (width + 2 * padding - kernel) // conv_stride + 1
            if use_maxpool and stride > 1:
                layers.append(nn.MaxPool2d(stride))
                height, width = height // stride, width // stride
            in_channels = out_channels
        if min(height, width) < 1:
            raise ValueError("Depth encoder configuration collapses the image spatial dimensions.")
        self.conv = nn.Sequential(*layers)
        self.head = MLP(in_channels * height * width, output_size, hidden_sizes, nonlinearity, last_activation)
        self.output_dim = output_size
        self.output_channels = None

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if torch.jit.is_scripting():
            return self._encode(depth)
        if self.training and torch.is_grad_enabled() and self.max_batch_size > 0:
            if depth.shape[0] > self.max_batch_size:
                return self._encode_checkpointed(depth)
        return self._encode(depth)

    def _encode(self, depth: torch.Tensor) -> torch.Tensor:
        depth = (depth.float() - self.input_min) * self.input_scale
        return self.head(self.conv(depth).flatten(start_dim=1))

    @torch.jit.unused
    def _encode_checkpointed(self, depth: torch.Tensor) -> torch.Tensor:
        # Keep byte-depth inputs, not full-batch CNN activations, for backward.
        # Non-reentrant checkpointing also computes parameter gradients when
        # depth is uint8 and therefore cannot require gradients.
        return torch.cat([
            checkpoint(self._encode, chunk, use_reentrant=False)
            for chunk in depth.split(self.max_batch_size)
        ], dim=0)


class SoftMoE(nn.Module):
    """Dense softmax mixture of full expert MLPs, as in the legacy MoeLayer."""

    def __init__(
        self, input_dim: int, output_dim: int, num_experts: int,
        hidden_dims: list[int], gate_hidden_dims: list[int], activation: str,
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise ValueError("A mixture must contain at least one expert.")
        self.gate = (
            MLP(input_dim, num_experts, gate_hidden_dims, activation)
            if gate_hidden_dims else nn.Linear(input_dim, num_experts)
        )
        self.experts = nn.ModuleList([
            MLP(input_dim, output_dim, hidden_dims, activation) for _ in range(num_experts)
        ])

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        weights = self.gate(latent).softmax(dim=-1)
        outputs = torch.stack([expert(latent) for expert in self.experts], dim=1)
        return torch.einsum("be,beo->bo", weights, outputs)


class EncoderMoEModel(CNNModel):
    """RSL-RL actor with byte-depth CNNs and a soft mixture head.

    Forward, normalization, Gaussian statistics/log-probabilities, recurrent no-op
    hooks and JIT/ONNX export are inherited from upstream CNNModel/MLPModel.
    Only construction differs: the legacy encoder and MoE replace their CNN/MLP.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: list[int] = (256, 128, 64),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        num_moe_experts: int = 4,
        moe_gate_hidden_dims: list[int] = (),
        encoder_obs_groups: list[str] = ("depth",),
        encoder_cfg: dict | None = None,
    ) -> None:
        # Initialize exactly the upstream model attributes, without allocating a
        # temporary MLP/CNN that would immediately be discarded.
        nn.Module.__init__(self)
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)
        if set(self.obs_groups_2d) != set(encoder_obs_groups):
            raise ValueError("encoder_obs_groups must match the actor's image observation groups.")
        if encoder_cfg is None:
            raise ValueError("encoder_cfg is required for EncoderMoEModel.")
        self.cnns = nn.ModuleDict({
            group: DepthEncoder(tuple(obs[group].shape[1:]), **encoder_cfg) for group in self.obs_groups_2d
        })
        self.cnn_latent_dim = sum(encoder.output_dim for encoder in self.cnns.values())
        self.obs_normalization = obs_normalization
        self.obs_normalizer = EmpiricalNormalization(self.obs_dim) if obs_normalization else nn.Identity()
        self.distribution = None
        head_output_dim = output_dim
        if distribution_cfg is not None:
            distribution_class, distribution_kwargs = resolve_class(distribution_cfg)
            self.distribution = distribution_class(output_dim, **distribution_kwargs)
            head_output_dim = self.distribution.input_dim
        if not isinstance(head_output_dim, int):
            raise ValueError("EncoderMoEModel requires a flat distribution input (e.g. GaussianDistribution).")
        self.mlp = SoftMoE(
            self._get_latent_dim(), head_output_dim, num_moe_experts,
            list(hidden_dims), list(moe_gate_hidden_dims), activation,
        )
        if self.distribution is not None:
            for expert in self.mlp.experts:
                self.distribution.init_mlp_weights(expert)
