"""SSR lanes. The collision mesh and privileged 2.5 cm height queries share geometry."""

import numpy as np
import torch
import trimesh

TERRAINS = ("slope", "stairs", "discrete", "gap", "platform")
PITCH = 0.025


def lane(kind, difficulty):
    """Return meshes in the positive quadrant and heights indexed by [x, y]."""
    d = difficulty
    meshes = []
    x = (np.arange(320) + 0.5) * PITCH
    y = (np.arange(160) + 0.5) * PITCH
    heights = np.zeros((320, 160), dtype=np.float32)

    def box(start, end, top, low=0.0, high=4.0, bottom=-0.7):
        mesh = trimesh.creation.box(extents=(end - start, high - low, top - bottom))
        mesh.apply_translation(((start + end) / 2, (low + high) / 2, (top + bottom) / 2))
        meshes.append(mesh)
        heights[np.ix_((x >= start) & (x < end), (y >= low) & (y < high))] = top
        return mesh

    if kind == "slope":
        grade = np.tan(np.deg2rad(20 * d))
        for a, b in ((0, 2), (2, 4), (4, 6), (6, 8)):
            mesh = box(a, b, 0, bottom=-1.0)
            top = mesh.vertices[:, 2] > -0.5
            mesh.vertices[top, 2] = (2 - np.abs(mesh.vertices[top, 0] % 4 - 2)) * grade
        heights[:] = (2 - np.abs(x[:, None] % 4 - 2)) * grade
    elif kind == "stairs":
        length = 0.4 - 0.15 * d
        edges = [0, *np.arange(4.8, 7.6, length), 8]
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            box(a, b, min(i, len(edges) - 2 - i) * (0.05 + 0.15 * d))
    elif kind == "discrete":
        box(0, 8, 0)
        rng = np.random.default_rng(int(d * 1e6))
        for a in np.arange(4.8, 7.6, 0.55):
            for b in np.arange(0.0, 4.0, 0.5):
                if rng.random() < 0.7:
                    box(a, a + 0.4, 0.05 + 0.15 * d, b, b + 0.45, bottom=-0.01)
    elif kind == "gap":
        width = 0.1 + 0.7 * d
        box(0, 5.3, 0)
        box(5.3, 5.3 + width, -0.3 - 0.3 * d)
        box(5.3 + width, 8, 0)
    elif kind == "platform":
        box(0, 5, 0)
        box(5, 6.5, 0.05 + 0.35 * d)
        box(6.5, 8, 0)
    else:
        raise ValueError(kind)
    return meshes, heights


def heights_at(terrain, xy):
    """World coordinates, including adjacent difficulty rows and flat border."""
    grid = terrain.terrain_generator.ssr_heights
    ids = ((xy + xy.new_tensor(grid.shape) * (0.5 * PITCH)) / PITCH).floor().long()
    i, j = ids.unbind(-1)
    inside = (i >= 0) & (j >= 0) & (i < grid.size(0)) & (j < grid.size(1))
    return torch.where(inside, grid[i.clamp(0, grid.size(0) - 1), j.clamp(0, grid.size(1) - 1)], 0.0)


def rotate(xy, yaw):
    x, y = xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((x * c - y * s, x * s + y * c), -1)


def patch(nx, ny, spacing, device):
    x = (torch.arange(nx, device=device) - (nx - 1) / 2) * spacing
    y = (torch.arange(ny, device=device) - (ny - 1) / 2) * spacing
    return torch.cartesian_prod(x, y)


def guidance(terrain, pose, contact, mu, sigma, level, epsilon):
    """Equations 2–3, nine quadrature points and a 10 by 5 sole grid."""
    base, yaw, feet, angles, kind, difficulty = pose.split([3, 1, 6, 2, 1, 1], -1)
    feet = feet.reshape(-1, 2, 3)
    offsets = patch(10, 5, PITCH, pose.device)
    stance = feet[..., None, :2] + rotate(offsets, angles[..., None])
    actual = heights_at(terrain, stance)
    rho = (feet[..., 2:3] - actual >= epsilon).float().mean(-1)

    nodes = patch(3, 3, 1.0, pose.device)
    weights = (-0.5 * nodes.square().sum(-1)).softmax(0)
    centers = mu[..., None, :] + sigma[..., None, None] * nodes
    points = centers[..., None, :] + offsets
    world = base[:, None, None, None, :2] + rotate(points, yaw[:, :, None, None])
    imagined = heights_at(terrain, world)
    missing = (imagined.amax(-1, keepdim=True) - imagined >= epsilon).float().mean(-1)
    swing = (missing @ weights) * (difficulty >= level)
    deficit = torch.where(contact.bool(), rho, swing) * (kind != 0)
    return (-deficit.sum(-1).square() / 0.0625).exp()
