# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Clean Newton viewport following the first G1 without changing scene geometry."""

import warp as wp

from isaaclab_visualizers.newton.newton_visualizer import NewtonGLVisualizer


class G1ParkourVisualizer(NewtonGLVisualizer):
    """Keep env_0's pelvis in view across locomotion and terrain resets."""

    def initialize(self, scene_data_provider) -> None:
        super().initialize(scene_data_provider)
        self._root_body_index = next(
            index
            for index, label in enumerate(self.backend.model.body_label)
            if "/env_0/" in label and label.endswith("/pelvis")
        )
        self._pre_step()

    def _apply_viewer_post_init(self) -> None:
        super()._apply_viewer_post_init()
        # Newton 1.6 exposes this on ViewerGL, not NewtonGLVisualizerCfg. H toggles it back on.
        self._viewer.show_ui = False

    def _pre_step(self) -> None:
        super()._pre_step()
        # Read only one root translation, not every body's GPU transform.
        root = wp.to_torch(self.backend.state_0.body_q)[self._root_body_index, :3].tolist()
        eye = tuple(position + offset for position, offset in zip(root, self.cfg.eye))
        target = tuple(position + offset for position, offset in zip(root, self.cfg.lookat))
        self._apply_camera_pose((eye, target))
