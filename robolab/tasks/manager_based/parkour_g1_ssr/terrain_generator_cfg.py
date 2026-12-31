"""Appendix A.1, one column per terrain family."""

import numpy as np
import torch
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass
from robolab.terrains.terrain_generator import FiledTerrainGenerator
from robolab.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg
from .surfaces import TERRAINS, lane


def lane_mesh(difficulty, cfg):
    meshes, _ = lane(cfg.kind, difficulty)
    return meshes, np.array([4.0, 2.0, 0.0])


@configclass
class LaneCfg(SubTerrainBaseCfg):
    function = lane_mesh
    kind: str = "slope"


class LaneGenerator(FiledTerrainGenerator):
    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        # FiledTerrainGenerator emits cells in column-major order.
        fields = [lane(cell.kind, cell.difficulty)[1] for cell in self.subterrain_specific_cfgs]
        field = np.stack(fields).reshape(cfg.num_cols, cfg.num_rows, 320, 160)
        field = field.transpose(1, 2, 0, 3).reshape(cfg.num_rows * 320, cfg.num_cols * 160)
        self.ssr_heights = torch.as_tensor(field, device=device)


ROUGH_TERRAINS_CFG = FiledTerrainGeneratorCfg(
    class_type=LaneGenerator,
    seed=0,
    size=(8.0, 4.0),
    border_width=8.0,
    num_rows=20,
    num_cols=5,
    curriculum=True,
    use_cache=False,
    one_col_per_subterrain=True,
    sub_terrains={name: LaneCfg(kind=name, proportion=0.2) for name in TERRAINS},
)
