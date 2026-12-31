"""SSR commands, privileged state and Table 6 locomotion terms."""

import math
import torch
from isaaclab.managers import CommandTerm
from isaaclab.utils.math import quat_apply, quat_apply_inverse, wrap_to_pi

from ..surfaces import heights_at, patch, rotate


def tensor(value):
    return getattr(value, "torch", value)


def foot_ids(env):
    if not hasattr(env, "_ssr_ids"):
        names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        env._ssr_ids = (
            env.scene["robot"].find_bodies(names, preserve_order=True)[0],
            env.scene["contact_forces"].find_bodies(names, preserve_order=True)[0],
        )
    return env._ssr_ids


def geometry(env):
    data = env.scene["robot"].data
    terrain = env.scene.terrain
    ids, _ = foot_ids(env)
    q = tensor(data.body_quat_w)[:, ids]
    pos = tensor(data.body_pos_w)[:, ids]
    # G1 ankle roll origin to sole center, in link coordinates.
    sole = pos + quat_apply(q, pos.new_tensor([0.039, 0.0, -0.035]).expand_as(pos))
    forward = quat_apply(q, pos.new_tensor([1.0, 0.0, 0.0]).expand_as(pos))
    return torch.cat(
        (
            tensor(data.root_pos_w),
            tensor(data.heading_w)[:, None],
            sole.flatten(1),
            torch.atan2(forward[..., 1], forward[..., 0]),
            terrain.terrain_types[:, None],
            terrain.terrain_levels[:, None],
        ),
        -1,
    )


def contacts(env):
    forces = tensor(env.scene["contact_forces"].data.net_normal_forces_w)[:, foot_ids(env)[1]]
    return forces, forces.norm(dim=-1) > 1.0


def privileged(env, asset_cfg):
    data = env.scene["robot"].data
    terrain = env.scene.terrain
    ids, _ = foot_ids(env)
    pose = geometry(env)
    base, heading = pose[:, :3], pose[:, 3:4]
    sole = pose[:, 4:10].reshape(-1, 2, 3)
    if not hasattr(env, "_ssr_patches"):
        env._ssr_patches = patch(21, 11, 0.1, env.device), patch(13, 9, 0.05, env.device)
    b, f = env._ssr_patches
    body_map = base[:, 2:3] - heights_at(terrain, base[:, None, :2] + rotate(b, heading))
    foot_map = sole[..., 2:3] - heights_at(terrain, sole[..., None, :2] + rotate(f, pose[:, 10:12, None]))
    limbs = tensor(data.body_pos_w)[:, asset_cfg.body_ids] - base[:, None]
    limbs = quat_apply_inverse(tensor(data.root_quat_w)[:, None].expand(-1, limbs.size(1), -1), limbs)
    vel = tensor(data.body_lin_vel_w)[:, ids]
    vel = torch.cat((rotate(vel[..., :2], -heading), vel[..., 2:]), -1)
    return torch.cat(
        (
            0.25 * tensor(data.root_ang_vel_b),
            tensor(data.projected_gravity_b),
            env.command_manager.get_command("base_velocity"),
            tensor(data.joint_pos) - tensor(data.default_joint_pos),
            0.05 * (tensor(data.joint_vel) - tensor(data.default_joint_vel)),
            tensor(env.action_manager.action),
            tensor(data.root_lin_vel_b),
            vel.flatten(1),
            contacts(env)[1].float(),
            limbs.flatten(1),
            foot_map.flatten(1),
            body_map,
        ),
        -1,
    )


class TraversalCommand(CommandTerm):
    """Tables 4–5. Track world x until the highest row has been cleared."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.terrain = env.scene.terrain
        self.velocity = torch.zeros(env.num_envs, 3, device=env.device)
        self.free = torch.zeros_like(self.velocity)
        self.speed = self.velocity[:, 0].clone()
        self.target = self.speed.clone()
        self.cleared = torch.zeros_like(self.speed, dtype=torch.bool)
        self.metrics["tracking_exp_vel_xy"] = self.speed.clone()
        self.metrics["tracking_exp_vel_yaw"] = self.speed.clone()

    @property
    def command(self):
        return self.velocity

    def _resample_command(self, env_ids):
        kind = self.terrain.terrain_types[env_ids].long()
        r = torch.rand(len(kind), 5, device=self.device)
        self.speed[env_ids] = torch.where(kind == 0, 2 * r[:, 0] - 1, 1.2 * r[:, 0])
        angle = r.new_tensor([80, 30, 30, 15, 15])[kind]
        self.target[env_ids] = (2 * r[:, 1] - 1) * angle * (math.pi / 180)
        self.free[env_ids] = (2 * r[:, 2:] - 1) * r.new_tensor([1.0, 0.4, 1.2])
        self.cleared[env_ids] = False
        self._update_command()

    def _update_command(self):
        yaw = tensor(self.robot.data.heading_w)
        self.velocity[:, 0] = self.speed * yaw.cos()
        self.velocity[:, 1] = -self.speed * yaw.sin()
        self.velocity[:, 2] = (2 * wrap_to_pi(self.target - yaw)).clamp(-1.2, 1.2)
        last = self.terrain.terrain_levels == self.terrain.cfg.terrain_generator.num_rows - 1
        self.cleared |= last & (tensor(self.robot.data.root_pos_w)[:, 0] > self.terrain.env_origins[:, 0] + 4)
        self.velocity.copy_(torch.where(self.cleared[:, None], self.free, self.velocity))

    def _update_metrics(self):
        xy, yaw = tracking(self._env, self.velocity)
        self.metrics["tracking_exp_vel_xy"] += xy / self._env.max_episode_length
        self.metrics["tracking_exp_vel_yaw"] += yaw / self._env.max_episode_length


def tracking(env, cmd):
    data = env.scene["robot"].data
    xy = (tensor(data.root_lin_vel_b)[:, :2] - cmd[:, :2]).square().sum(-1)
    yaw = (tensor(data.root_ang_vel_b)[:, 2] - cmd[:, 2]).square()
    return (-xy / 0.25).exp(), (-yaw / 0.25).exp()


def locomotion(env, target_height=0.68):
    d = env.scene["robot"].data
    cmd = env.command_manager.get_command("base_velocity")
    xy, yaw = tracking(env, cmd)
    pose = geometry(env)
    h = pose[:, 2] - heights_at(env.scene.terrain, pose[:, :2])
    reward = xy + 0.8 * yaw + 0.4 * (-(h - target_height).square() / 0.01).exp()
    reward += 0.5 * (-tensor(d.projected_gravity_b)[:, :2].square().sum(-1) / 0.01).exp()
    reward += 0.25 * (-tensor(d.root_ang_vel_b)[:, :2].square().sum(-1) / 0.25).exp()

    action = tensor(env.action_manager.action)
    prev = tensor(env.action_manager.prev_action)
    if not hasattr(env, "_prev2"):
        env._prev2 = torch.zeros_like(prev)
        env._since_single = torch.full_like(h, 1.0)
    reward -= 0.12 * (action - prev).square().mean(-1)
    reward -= 0.06 * (action - 2 * prev + env._prev2).square().mean(-1)
    env._prev2.copy_(prev)
    q = tensor(d.joint_pos)
    dq = tensor(d.joint_vel) / tensor(d.joint_vel_limits).clamp_min(0.001)
    torque = tensor(d.computed_torque) / tensor(d.joint_effort_limits).clamp_min(0.001)
    limits = tensor(d.default_joint_pos_limits)
    deviation = (q - tensor(d.default_joint_pos)).abs().mean(-1)
    idle = cmd.norm(dim=-1) <= 0.15
    reward -= 0.96 * dq.square().mean(-1) + 0.6 * torque.square().mean(-1)
    reward -= (1.8 + 0.12 * idle) * deviation
    reward -= 1.5 * ((q < limits[..., 0]) | (q > limits[..., 1])).float().mean(-1)
    reward -= 6 * ((dq.abs() > 1).float() + (torque.abs() > 1).float()).mean(-1)

    ids, sensors = foot_ids(env)
    force, contact = contacts(env)
    env._since_single = torch.where(contact.sum(-1) == 1, 0.0, env._since_single + env.step_dt)
    reward += 0.2 * (idle | (env._since_single <= 0.2))
    v = tensor(d.body_lin_vel_w)[:, ids]
    reward -= ((1.3 * v[..., 2].square() + 0.2 * v[..., :2].square().sum(-1)) * contact).sum(-1)
    sensor = env.scene["contact_forces"]
    first = tensor(sensor.compute_first_contact(env.step_dt))[:, sensors]
    reward -= 2 * ((tensor(sensor.data.last_air_time)[:, sensors] - 0.4).relu() * first).sum(-1)
    reward -= 2 * (force[..., :2].norm(dim=-1) > 3 * force[..., 2].abs()).sum(-1)
    lateral = rotate(pose[:, 4:6] - pose[:, 7:9], -pose[:, 3])[:, 1].abs()
    return reward + 0.08 * ((lateral - 0.22).clamp_max(0) / 0.03).exp()


def gap_fall(env):
    pose = geometry(env)
    return (pose[:, 12] == 3) & (pose[:, [6, 9]].amin(-1) < -0.15)
