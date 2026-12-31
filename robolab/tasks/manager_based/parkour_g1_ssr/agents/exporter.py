"""Export a single deterministic recurrent policy with explicit GRU memory."""

import copy
from pathlib import Path

import torch
from torch import nn


class Deployment(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, history, depth_uint8, hidden):
        x, hidden = self.policy.encode(history, depth_uint8, hidden)
        return self.policy.mean(x), hidden


def export_policy(runner, path):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    model = Deployment(copy.deepcopy(runner.alg.get_policy()).cpu().eval())
    args = (torch.zeros(1, 624), torch.zeros(1, 1, 36, 36, dtype=torch.uint8), torch.zeros(1, 2, 128))
    torch.jit.trace(model, args).save(str(path / "policy.pt"))
    torch.onnx.export(
        model,
        args,
        path / "policy.onnx",
        opset_version=18,
        dynamo=False,
        input_names=["history", "depth_uint8", "hidden"],
        output_names=["action", "next_hidden"],
    )
