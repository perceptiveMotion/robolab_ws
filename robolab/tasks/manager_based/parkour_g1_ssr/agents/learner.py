"""Task-local OnPolicyRunner algorithm for SSR (Secs. 3.1–3.4)."""

import math

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F

from ..surfaces import guidance, rotate
from .networks import BASE_MAP, FOOT_MAP, STATE, Policy, current, mlp


def touchdown_targets(pose, contact, next_pose, next_contact, done):
    """Scan backwards to the nearest future contact, independently for each foot.

    Each target is in the yaw frame at the prediction time. Unfinished swings
    and transitions into reset observations carry no supervision.
    """
    landing = torch.zeros_like(next_pose[0, :, 4:8]).reshape(-1, 2, 2)
    known = torch.zeros_like(contact[0], dtype=torch.bool)
    targets, valid = [], []
    for t in reversed(range(len(pose))):
        hit = next_contact[t].bool()
        known = (known | hit) & ~done[t, :, None]
        sole = next_pose[t, :, 4:10].reshape(-1, 2, 3)
        landing = torch.where(hit[..., None], sole[..., :2], landing)
        targets.append(rotate(landing - pose[t, :, None, :2], -pose[t, :, 3:4]))
        valid.append(known & ~contact[t].bool())
    return torch.stack(targets[::-1]), torch.stack(valid[::-1])


def gaussian(params):
    params = params.reshape(-1, 2, 3)
    return params[..., :2], F.softplus(params[..., 2]) + 0.005


def gaussian_loss(params, target, valid):
    mu, sigma = gaussian(params)
    nll = (mu - target).square().sum(-1) / (2 * sigma.square()) + 2 * sigma.log()
    return (nll * valid).sum() / valid.sum().clamp_min(1)


class SSR:
    @classmethod
    def construct_algorithm(cls, obs, env, cfg, device):
        if cfg.get("multi_gpu"):
            raise NotImplementedError("SSR currently supports one training process.")
        expected = {
            "policy": (624,),
            "depth": (1, 36, 36),
            "critic": (STATE,),
            "geometry": (14,),
            "disc": (5, 73),
            "disc_demo": (5, 73),
        }
        for key, shape in expected.items():
            if tuple(obs[key].shape[1:]) != shape:
                raise ValueError(f"SSR expected {key} {shape}, got {obs[key].shape}")
        return cls(
            env.unwrapped, cfg["algorithm"], device, cfg["actor"]["hidden_dims"], cfg["critic"]["hidden_dims"]
        )

    def __init__(self, env, cfg, device, actor_dims, critic_dims):
        self.env, self.cfg, self.device = env, cfg, device
        self.learning_rate = cfg["learning_rate"]
        self.actor = Policy(env.scene["robot"].joint_names, cfg["min_std"], actor_dims).to(device)
        self.critics = nn.ModuleList(mlp([STATE, *critic_dims, 1]) for _ in range(3)).to(device)
        self.decoders = nn.ModuleList(mlp([16, 128, 256, n]) for n in (FOOT_MAP, BASE_MAP, 78)).to(device)
        self.predictor = mlp([STATE + 23, 256, 128, 6]).to(device)
        self.discs = nn.ModuleList(mlp([365, 512, 256, 128, 1], nn.ReLU) for _ in range(5)).to(device)
        self.modules = dict(
            actor=self.actor,
            critics=self.critics,
            decoders=self.decoders,
            predictor=self.predictor,
            discriminators=self.discs,
        )
        groups = {
            "ppo": [p for name, p in self.actor.named_parameters() if not name.startswith("encoder.")]
            + list(self.critics.parameters()),
            "encoder": list(self.actor.encoder.parameters()) + list(self.decoders.parameters()),
            "prediction": list(self.predictor.parameters()),
            "amp": list(self.discs.parameters()),
        }
        self.optimizers = {
            name: torch.optim.Adam(
                params, lr=self.learning_rate, weight_decay=cfg["discriminator_decay"] if name == "amp" else 0.0
            )
            for name, params in groups.items()
        }
        self.memory = torch.zeros(env.num_envs, 2, 128, device=device)
        self.steps = []
        self.pending = None

    def get_policy(self):
        return self.actor

    def train_mode(self):
        for module in self.modules.values():
            module.train()

    def eval_mode(self):
        for module in self.modules.values():
            module.eval()
        self.actor.reset()

    def save(self):
        return {
            **{k: m.state_dict() for k, m in self.modules.items()},
            "optimizers": {k: opt.state_dict() for k, opt in self.optimizers.items()},
        }

    def load(self, state, load_cfg=None, strict=True):
        for name, module in self.modules.items():
            if load_cfg is None or load_cfg.get(name):
                module.load_state_dict(state[name], strict=strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            for name, opt in self.optimizers.items():
                opt.load_state_dict(state["optimizers"][name])
            self.learning_rate = self.optimizers["ppo"].param_groups[0]["lr"]
        self.steps.clear()
        self.pending = None
        self.memory = torch.zeros_like(self.memory)
        return load_cfg is None or load_cfg.get("iteration", False)

    def values(self, state):
        return torch.cat([v(state) for v in self.critics], -1)

    def discriminate(self, motion, kind):
        scores = torch.cat([disc(motion) for disc in self.discs], -1)
        return scores.gather(1, kind.long().reshape(-1, 1)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        if not self.steps:
            self.initial = self.memory.clone()
        p, depth = obs["policy"], obs["depth"]
        state, pose = obs["critic"], obs["geometry"]
        x, self.memory = self.actor.encode(p, depth, self.memory)
        mean = self.actor.mean(x)
        distribution = Normal(mean, self.actor.output_std)
        action = distribution.sample()
        mu, sigma = gaussian(self.predictor(torch.cat((state, action), -1)))
        support = guidance(
            self.env.scene.terrain,
            pose,
            state[:, 87:89],
            mu,
            sigma,
            self.cfg["guidance_start_level"],
            self.cfg["support_epsilon"],
        )
        self.steps.append(
            dict(
                p=p.clone(),
                depth=depth.clone(),
                state=state.clone(),
                pose=pose.clone(),
                x=x,
                mean=mean,
                action=action,
                support=support,
                values=self.values(state),
                logp=distribution.log_prob(action).sum(-1),
            )
        )
        return action

    @torch.no_grad()
    def process_env_step(self, obs, rewards, dones, extras):
        step = self.steps[-1]
        done = dones.bool().flatten()
        self.memory = self.memory.masked_fill(done[:, None, None], 0.0)
        terminal = extras.get("final_obs")

        def after(key):
            value = obs[key]
            if terminal is None:
                return value
            mask = done.view(-1, *([1] * (value.ndim - 1)))
            return torch.where(mask, terminal[key].to(self.device), value)

        motion = after("disc").flatten(1)
        score = self.discriminate(motion, step["pose"][:, 12])
        style = (1.0 - 0.25 * (score - 1.0).square()).relu()
        # Isaac Lab integrates environment rewards over dt.
        r = torch.stack((rewards.flatten(), step["support"] * self.env.step_dt, style * self.env.step_dt), -1)
        state = after("critic")
        if "time_outs" in extras:
            bootstrap = self.values(state) if terminal is not None else step["values"]
            r += self.cfg["gamma"] * bootstrap * extras["time_outs"].to(self.device).reshape(-1, 1)
        step.update(
            done=done,
            rewards=r,
            style=style,
            motion=motion.clone(),
            reference=after("disc_demo").flatten(1).clone(),
            next_p=current(after("policy")),
            next_pose=after("geometry").clone(),
            next_contact=state[:, 87:89].clone(),
        )

    @torch.no_grad()
    def compute_returns(self, obs):
        bootstrap = self.values(obs["critic"])
        gae = torch.zeros_like(bootstrap)
        for step in reversed(self.steps):
            discount = self.cfg["gamma"] * (~step["done"][:, None])
            delta = step["rewards"] + discount * bootstrap - step["values"]
            gae = delta + discount * self.cfg["lam"] * gae
            step["returns"] = step["values"] + gae
            step["adv"] = gae
            bootstrap = step["values"]

    def _step(self, key, loss):
        opt = self.optimizers[key]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], self.cfg["max_grad_norm"])
        opt.step()

    def _encoder(self, batch, ids):
        # Truncated BPTT on original observations only. Keep complete time
        # sequences together and zero memory at every episode boundary.
        encoder = self.actor.encoder
        p, depth = batch["p"][:, ids], batch["depth"][:, ids]
        gates, velocity = encoder.features(p.flatten(0, 1), depth.flatten(0, 1))
        h = self.initial[ids].clone()
        hidden = []
        for gate, done in zip(gates.reshape(len(p), len(ids), 2, -1), batch["done"][:, ids]):
            h = encoder.recurrent(gate, h)
            hidden.append(h)
            h = h.masked_fill(done[:, None, None], 0.0)
        latent, logvar = encoder.latent(torch.cat(hidden))
        foot, base, mu = latent.chunk(3, -1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        state = batch["state"][:, ids].flatten(0, 1)
        next_p = batch["next_p"][:, ids].flatten(0, 1)
        valid = ~batch["done"][:, ids].flatten()
        losses = {
            "foot_map": F.mse_loss(self.decoders[0](foot), state[:, -FOOT_MAP - BASE_MAP : -BASE_MAP]),
            "body_map": F.mse_loss(self.decoders[1](base), state[:, -BASE_MAP:]),
            "velocity": F.mse_loss(velocity, state[:, 78:81]),
            "next_proprio": (((self.decoders[2](z) - next_p).square().mean(-1)) * valid).sum()
            / valid.sum().clamp_min(1),
            "vae_kl": 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean(),
        }
        self._step(
            "encoder",
            losses["foot_map"]
            + 2 * losses["body_map"]
            + 2 * losses["velocity"]
            + 5 * losses["next_proprio"]
            + losses["vae_kl"],
        )
        return losses

    def _ppo(self, b):
        mirror = self.actor.encoder.mirror

        def aug(x, transform):
            return torch.cat((x, transform(x)))

        x = aug(b["x"], mirror.actor)
        state = aug(b["state"], mirror.state)
        action = aug(b["action"], mirror.action)
        mean = self.actor.mean(x)
        dist = Normal(mean, self.actor.output_std)
        clip = self.cfg["clip_param"]
        with torch.no_grad():
            old = Normal(b["mean"], self.old_std)
            kl = kl_divergence(old, Normal(mean[: len(b["x"])], self.actor.output_std)).sum(-1).mean()
            if self.cfg["schedule"] == "adaptive":
                target = self.cfg["desired_kl"]
                if kl > 2 * target:
                    self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                elif 0 < kl < 0.5 * target:
                    self.learning_rate = min(0.01, self.learning_rate * 1.5)
                self.optimizers["ppo"].param_groups[0]["lr"] = self.learning_rate

        ratio = (dist.log_prob(action).sum(-1) - b["logp"].repeat(2)).clamp(-20, 20).exp()
        adv = b["adv"].repeat(2)
        surrogate = -torch.minimum(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
        values = self.values(state)
        returns = b["returns"].repeat(2, 1)
        error = (values - returns).square()
        if self.cfg["use_clipped_value_loss"]:
            old_values = b["values"].repeat(2, 1)
            clipped = old_values + (values - old_values).clamp(-clip, clip)
            error = torch.maximum(error, (clipped - returns).square())
        value_loss = error.mean()
        entropy = dist.entropy().sum(-1).mean()
        self._step(
            "ppo", surrogate + self.cfg["value_loss_coef"] * value_loss - self.cfg["entropy_coef"] * entropy
        )
        with torch.no_grad():
            self.actor.log_std.clamp_(min=math.log(self.cfg["min_std"]))
        return dict(surrogate=surrogate, value=value_loss, entropy=entropy, policy_kl=kl)

    def _amp(self, b):
        kind = b["pose"][:, 12]
        demo = b["reference"].requires_grad_(True)
        real = self.discriminate(demo, kind)
        fake = self.discriminate(b["motion"], kind)
        gradient = torch.autograd.grad(real.sum(), demo, create_graph=True)[0]
        penalty = gradient.square().sum(-1).mean()
        loss = 0.5 * ((real - 1).square() + (fake + 1).square()).mean()
        self._step("amp", loss + self.cfg["gradient_penalty"] * penalty)
        return dict(discriminator=loss, gradient_penalty=penalty)

    def _labels(self, batch):
        # Retain unresolved samples for one more rollout without training twice
        # on contacts already resolved in the previous batch.
        window = {k: batch[k] for k in ("pose", "next_pose", "next_contact", "done", "state", "action")}
        window["contact"] = window["state"][..., 87:89]
        length = len(window["pose"])
        if self.pending is not None:
            window = {k: torch.cat((self.pending[k], v)) for k, v in window.items()}
        target, valid = touchdown_targets(
            window["pose"], window["contact"], window["next_pose"], window["next_contact"], window["done"]
        )
        if self.pending is not None:
            valid[:-length] &= ~self.pending["resolved"]
        self.pending = {k: v[-length:].clone() for k, v in window.items()}
        self.pending["resolved"] = valid[-length:].clone()
        inputs = torch.cat((window["state"], window["action"]), -1)
        return inputs.flatten(0, 1), target.flatten(0, 1), valid.flatten(0, 1)

    def update(self):
        batch = {key: torch.stack([step[key] for step in self.steps]) for key in self.steps[0]}
        self.steps.clear()
        self.old_std = self.actor.output_std.detach().clone()
        adv = batch["adv"]
        adv = (adv - adv.mean((0, 1))) / adv.std((0, 1), unbiased=False).clamp_min(1.0e-6)
        batch["adv"] = adv @ adv.new_tensor(self.cfg["advantage_weights"])
        inputs, target, valid = self._labels(batch)
        count = min(self.cfg["num_mini_batches"], self.env.num_envs)
        metrics = {}

        def record(items):
            for key, value in items.items():
                metrics.setdefault(key, []).append(value.detach())

        for _ in range(self.cfg["num_learning_epochs"]):
            for ids in torch.randperm(len(batch["adv"].flatten()), device=self.device).tensor_split(count):
                b = {
                    k: batch[k].flatten(0, 1)[ids]
                    for k in ("x", "state", "action", "mean", "logp", "adv", "returns", "values")
                }
                record(self._ppo(b))
        for ids in torch.randperm(self.env.num_envs, device=self.device).tensor_split(count):
            record(self._encoder(batch, ids))
            record(self._amp({k: batch[k][:, ids].flatten(0, 1) for k in ("pose", "reference", "motion")}))
        for ids in torch.randperm(len(inputs), device=self.device).tensor_split(count):
            nll = gaussian_loss(self.predictor(inputs[ids]), target[ids], valid[ids])
            self._step("prediction", nll)
            record({"foothold_nll": nll})
        record(
            {
                "label_fraction": valid.float().mean(),
                "support_reward": batch["support"].mean(),
                "style_reward": batch["style"].mean(),
            }
        )
        return {key: torch.stack(values).mean().item() for key, values in metrics.items()}
