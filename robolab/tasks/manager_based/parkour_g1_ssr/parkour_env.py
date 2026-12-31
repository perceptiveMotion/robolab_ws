"""Keep the AMP loader and its FK, route reference clips by terrain family."""

import torch
from robolab.tasks.manager_based.amp.amp_env import AmpEnv


def reference_weights(names, weights):
    # Use all available flat clips. Forward walking is a shared fallback for
    # terrains without dedicated recordings in g1_23_amp.
    forward = [name.startswith("neutral_walk") for name in names]
    stairs = [name.startswith("stairs_") for name in names]
    masks = [[not s for s in stairs], [f or s for f, s in zip(forward, stairs)], forward, forward, forward]
    table = weights * weights.new_tensor(masks)
    if (table.sum(-1) <= 0).any():
        raise ValueError("Each terrain must have a nonempty reference motion pool.")
    return table


class ParkourEnv(AmpEnv):
    def load_managers(self):
        super().load_managers()
        animation = self.animation_manager.get_term("animation")
        dataset = animation.motion_data_term
        self._reference_weights = reference_weights(list(dataset.motion_weights_dict), dataset.motion_weights)

    def _sample_reference(self, ids):
        animation = self.animation_manager.get_term("animation")
        kind = self.scene.terrain.terrain_types[ids].long()
        motion = torch.multinomial(self._reference_weights[kind], 1).squeeze(-1)
        animation.motion_ids[ids] = motion
        animation.motion_durations[ids] = animation.motion_data_term.get_motion_durations(motion)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "_prev2"):
            self._prev2[env_ids] = 0
            self._since_single[env_ids] = 1
        self._sample_reference(env_ids)
        animation = self.animation_manager.get_term("animation")
        start = animation.motion_data_term.sample_times(
            animation.motion_ids[env_ids], truncate_time_end=animation.num_steps * self.step_dt
        )
        animation.motion_fetch_time[env_ids] = start[:, None] + animation.step_indices * self.step_dt
        animation._fetch_motion_data(env_ids)

    def step(self, action):
        # AnimationManager.update samples a fresh window after the physics step.
        self._sample_reference(slice(None))
        return super().step(action)
