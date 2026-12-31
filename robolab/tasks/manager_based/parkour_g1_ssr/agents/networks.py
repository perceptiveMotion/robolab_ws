"""SSR policy, Appendix B. The penultimate axis of paired features is the C2 orbit."""

import torch
from torch import nn
from torch.nn import functional as F

PROPRIO = 78
FOOT_MAP = 2 * 13 * 9
BASE_MAP = 21 * 11
STATE = PROPRIO + 3 + 6 + 2 + 18 + FOOT_MAP + BASE_MAP
ACTOR = PROPRIO + 3 + 48


def mlp(sizes, activation=nn.ELU):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        if i:
            layers.append(activation())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


def current(history):
    terms = history.split([24] * 3 + [184] * 3, -1)
    return torch.cat([t[..., -t.size(-1) // 8 :] for t in terms], -1)


class Mirror(nn.Module):
    def __init__(self, names):
        super().__init__()
        names = list(names)

        def opposite(name):
            if name.startswith("left_"):
                return "right_" + name[5:]
            if name.startswith("right_"):
                return "left_" + name[6:]
            return name

        order = [names.index(opposite(n)) for n in names]
        sign = [-1 if n.endswith(("_yaw_joint", "_roll_joint")) else 1 for n in names]
        self.register_buffer("order", torch.tensor(order))
        self.register_buffer("sign", torch.tensor(sign, dtype=torch.float))
        self.register_buffer("polar", torch.tensor([1.0, -1.0, 1.0]))
        self.register_buffer("command", torch.tensor([1.0, -1.0, -1.0]))

    def action(self, a):
        return a.index_select(-1, self.order) * self.sign

    def prop(self, x, history=1):
        parts = x.split([3 * history] * 3 + [23 * history] * 3, -1)
        out = [
            (t.unflatten(-1, (history, 3)) * s).flatten(-2)
            for t, s in zip(parts[:3], (-self.polar, self.polar, self.command))
        ]
        return torch.cat(out + [self.action(t.unflatten(-1, (history, 23))).flatten(-2) for t in parts[3:]], -1)

    def actor(self, x):
        p, v, z = x.split([78, 3, 48], -1)
        return torch.cat((self.prop(p), v * self.polar, z.unflatten(-1, (3, 2, 8)).flip(-2).flatten(-3)), -1)

    def state(self, x):
        p, v, fv, c, limbs, foot, base = x.split([78, 3, 6, 2, 18, FOOT_MAP, BASE_MAP], -1)

        def paired(t):
            return (t.unflatten(-1, (-1, 2, 3)).flip(-2) * self.polar).flatten(-3)

        return torch.cat(
            (
                self.prop(p),
                v * self.polar,
                paired(fv),
                c.flip(-1),
                paired(limbs),
                foot.unflatten(-1, (2, 13, 9)).flip((-3, -1)).flatten(-3),
                base.unflatten(-1, (21, 11)).flip(-1).flatten(-2),
            ),
            -1,
        )


class PairLinear(nn.Module):
    """Shared block matrix [[A,B],[B,A]]."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.layer = nn.Linear(inputs, outputs // 2)

    def forward(self, x):
        return self.layer(torch.cat((x, x.flip(-2)), -1))


def pair_mlp(sizes):
    return nn.Sequential(*(m for a, b in zip(sizes, sizes[1:]) for m in (PairLinear(a, b), nn.ELU())))


class MirrorConv(nn.Module):
    def __init__(self, inputs, outputs, kernel, stride):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs // 2, kernel, stride)
        self.lift = inputs == 1

    def forward(self, x):
        w, b = self.conv.weight, self.conv.bias
        other = w.flip(-1)
        if not self.lift:
            other = other.roll(w.size(1) // 2, 1)
        return F.elu(F.conv2d(x, torch.cat((w, other)), b.repeat(2), self.conv.stride))


class Encoder(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.mirror = Mirror(names)
        self.image = nn.Sequential(MirrorConv(1, 32, 8, 4), MirrorConv(32, 64, 4, 2), MirrorConv(64, 128, 3, 2))
        self.prop = pair_mlp([2 * 624, 512, 256, 128, 128])
        self.velocity = mlp([624, 512, 256, 128, 3])
        self.input_gates = PairLinear(256, 3 * 256)
        self.hidden_gates = PairLinear(256, 3 * 256)
        self.fusion = pair_mlp([256, 512, 256, 128, 48])
        self.heads = PairLinear(48, 64)

    def features(self, p, depth):
        image = self.image(depth.float() / 255.0).reshape(-1, 2, 64)
        pair = torch.stack((p, self.mirror.prop(p, 8)), -2)
        velocity = self.velocity(pair)
        v = 0.5 * (velocity[:, 0] + velocity[:, 1] * self.mirror.polar)
        return self.input_gates(torch.cat((self.prop(pair), image), -1)), v

    def recurrent(self, gates, h):
        r, u, n = gates.chunk(3, -1)
        hr, hu, hn = self.hidden_gates(h).chunk(3, -1)
        new = (n + (r + hr).sigmoid() * hn).tanh()
        return torch.lerp(new, h, (u + hu).sigmoid())

    def latent(self, h):
        heads = self.heads(self.fusion(h)).unflatten(-1, (4, 8)).transpose(-2, -3).flatten(-2)
        f, b, mu, logvar = heads.unbind(-2)
        return torch.cat((f, b, mu), -1), logvar.clamp(-10, 5)


class Policy(nn.Module):
    def __init__(self, names, min_std=0.2, hidden_dims=(1024, 512, 128)):
        super().__init__()
        self.min_std = min_std
        self.encoder = Encoder(names)
        self.experts = nn.ModuleList(mlp([ACTOR, *hidden_dims, 23]) for _ in range(5))
        self.gate = mlp([ACTOR, 128, 5])
        self.log_std = nn.Parameter(torch.zeros(23))
        self.register_buffer("memory", torch.empty(0, 2, 128), persistent=False)

    @property
    def output_std(self):
        return self.log_std.exp().clamp_min(self.min_std)

    def mean(self, x):
        outputs = torch.stack([expert(x) for expert in self.experts], -2)
        return (outputs * self.gate(x).softmax(-1).unsqueeze(-1)).sum(-2)

    def encode(self, p, depth, h):
        gates, velocity = self.encoder.features(p, depth)
        h = self.encoder.recurrent(gates, h)
        z, _ = self.encoder.latent(h)
        return torch.cat((current(p), velocity, z), -1), h

    def forward(self, obs):
        p = obs["policy"]
        if self.memory.size(0) != p.size(0):
            self.memory = p.new_zeros(p.size(0), 2, 128)
        x, self.memory = self.encode(p, obs["depth"], self.memory)
        return self.mean(x)

    def reset(self, dones=None):
        if dones is None:
            self.memory = self.memory.new_empty(0, 2, 128)
        else:
            self.memory = self.memory.masked_fill(dones.bool().reshape(-1, 1, 1), 0.0)
