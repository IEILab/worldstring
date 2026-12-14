"""Orthographic views of the initial and optimized poses with four loss curves."""

import numpy as np
import torch
from matplotlib.figure import Figure

from .field import ROOT
from .kinematics import frames, rotation_exp, transform_points


@torch.no_grad()
def surfaces(scene, poses):
    """Transform sampled surface positions and normals into world coordinates."""
    s = scene.scene
    samples = torch.load(
        ROOT / "assets/surfaces.pt",
        map_location=scene.initial.device,
        weights_only=True,
    )
    q = torch.as_tensor(poses, device=scene.initial.device)
    r, t = frames(
        q[:, :12],
        s["parents"],
        s["joints"],
        s["position"],
        s["rotation"],
        scene.fk.skew,
    )
    owners = samples["owners"].long()
    xyz, normals = samples["hand"].split(3, 1)
    wrist = rotation_exp(q[:, 15:]) @ s["home"]
    hand = (
        transform_points(r, t, owners, xyz) @ wrist.transpose(1, 2) + q[:, None, 12:15]
    )
    hand_normal = transform_points(
        r, torch.zeros_like(t), owners, normals
    ) @ wrist.transpose(1, 2)
    duck, duck_normal = samples["duck"].split(3, 1)
    duck = duck @ s["object_rotation"].T + s["object_center"]
    duck_normal = duck_normal @ s["object_rotation"].T
    return [
        (
            torch.cat((h, duck)).cpu().numpy(),
            torch.cat((n, duck_normal)).cpu().numpy(),
            len(h),
        )
        for h, n in zip(hand, hand_normal)
    ]


def render_pair(pair, azimuth=-56, elevation=18, size=520):
    """Depth-test circular samples. Both views use the same projection."""
    a, e = np.radians([azimuth, elevation])
    direction = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    basis = np.stack([right, np.cross(right, direction), direction], 1)
    positions = [p @ basis for p, _, _ in pair]
    screen = np.concatenate(positions)[:, :2]
    center = (screen.max(0) + screen.min(0)) / 2
    scale = (size - 46) / np.ptp(screen, axis=0).max()
    images = []
    for xyz, (_, normals, split) in zip(positions, pair):
        xy = np.rint((xyz[:, :2] - center) * scale + size / 2).astype(int)
        n = normals @ basis
        n[n[:, 2] < 0] *= -1
        light = np.clip(n @ np.array([-0.35, -0.65, 0.67]), 0, 1)
        colors = np.empty_like(n)
        colors[:split] = [74, 155, 212]
        colors[split:] = [255, 181, 52]
        colors = colors * (0.47 + 0.53 * light[:, None]) + 34 * light[:, None] ** 12
        colors = np.clip(colors, 0, 255).astype(np.uint8)
        # Process samples from far to near so the closest sample fills each pixel.
        order = xyz[:, 2].argsort()
        z = np.full((size, size), -np.inf)
        image = np.full((size, size, 3), 255, dtype=np.uint8)
        for y in range(-4, 5):
            for x in range(-4, 5):
                if x * x + y * y > 17:
                    continue
                u, v = (xy[order] + [x, y]).T
                visible = xyz[order, 2] > z[v, u]
                k = order[visible]
                z[v[visible], u[visible]] = xyz[k, 2]
                image[v[visible], u[visible]] = colors[k]
        images.append(image)
    return images


def plot_grasp(scene, poses, losses, idx, path):
    """Compare the chosen start and result from the side and above."""
    fig = Figure(figsize=(13.6, 7.6), facecolor="white")
    pair = surfaces(scene, poses[[0, -1], idx])
    oblique = render_pair(pair)
    overhead = render_pair(pair, azimuth=-98, elevation=76)
    ink = "#183951"
    for i, title in enumerate(["Initial pose", "Optimized grasp"]):
        x = 0.18 + i * 0.275
        fig.text(x, 0.94, title, ha="center", fontsize=16, fontweight="bold", color=ink)
        fig.text(
            x,
            0.895,
            f"Loss  {losses[[0, -1][i], idx]:.3f}",
            ha="center",
            color=ink,
            fontsize=12,
        )
        for row, images in enumerate((oblique, overhead)):
            ax = fig.add_axes([x - 0.13, 0.46 - row * 0.44, 0.26, 0.424])
            ax.imshow(images[i])
            ax.set_axis_off()
    for y, label in [(0.67, "Side view"), (0.23, "Top view")]:
        fig.text(
            0.029,
            y,
            label,
            rotation=90,
            ha="center",
            va="center",
            color=ink,
            fontsize=13,
        )
    ax = fig.add_axes([0.685, 0.18, 0.285, 0.63])
    for j, values in enumerate(losses.T):
        ax.semilogy(
            values,
            color="#13796c" if j == idx else "#adbdcd",
            lw=2 if j == idx else 1,
            zorder=3 if j == idx else 2,
            label=f"Candidate {j + 1} (selected)" if j == idx else None,
        )
    ax.set_title(
        "Four starting poses", fontsize=15, fontweight="bold", color=ink, pad=14
    )
    ax.set_xlabel("Adam updates")
    ax.set_ylabel("Grasp objective")
    ax.grid(alpha=0.18)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)
