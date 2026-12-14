"""Optimize four XHand poses using the hand and duck distance fields."""

import torch

from .field import ROOT, load_model
from .kinematics import XHand, rotation_exp

STEPS = 360
CANDIDATES = 4


class DuckGrasp:
    """Approach the duck from behind. Positions use meters and angles use radians."""

    def __init__(self, device="cpu"):
        s = self.scene = torch.load(
            ROOT / "assets/duck_scene.pt", map_location=device, weights_only=True
        )
        self.hand = load_model("xhand", device).network
        self.duck = load_model("duck", device).network
        self.duck_nodes, _ = self.duck.encode(s["initial"].new_zeros(1, 1, 3))
        self.fk = XHand(s)
        self.initial = s["initial"]
        self.qseed = self.initial[0, :12]
        # In the duck frame +X points toward the bill and +Z points up.
        self.target = s["object_center"]
        self.rotation = s["object_rotation"]
        self.tseed = self.initial[0, 12:15]
        self.object_world = (
            s["object_points"] @ s["object_rotation"].T + s["object_center"]
        )

    def object_distance(self, points):
        """Return signed distances in meters for points in the duck frame."""
        s = self.scene
        q = (points.reshape(1, -1, 3) - s["origin"]) / s["scale"]
        # Extend distances beyond the query cube by the distance to its boundary.
        bounded = q.clamp(-0.48, 0.48)
        _, d = self.duck.decode(bounded, self.duck_nodes)
        outside = (q - bounded).norm(dim=-1)
        d = torch.where(outside > 0, torch.relu(d) + outside, d)
        return d.reshape(points.shape[:-1]) * s["scale"]

    def geometry(self, pose):
        """Return wrist orientations and hand samples in world coordinates."""
        q, t, v = pose[:, :12], pose[:, 12:15], pose[:, 15:]
        R = rotation_exp(v) @ self.scene["home"]
        surface, pads = self.fk.surface(q)
        return (
            R,
            surface @ R.transpose(-1, -2) + t[:, None],
            pads @ R.transpose(-1, -2) + t[:, None],
        )

    def loss(self, pose):
        """Evaluate both contact directions and return per-pose losses and diagnostics."""
        s = self.scene
        q, t, v = pose[:, :12], pose[:, 12:15], pose[:, 15:]
        R, world, wp = self.geometry(pose)
        points = (torch.cat((world, wp), 1) - s["object_center"]) @ s["object_rotation"]
        distance = self.object_distance(points)
        hand_query = (
            0.8 * ((self.object_world[None] - t[:, None]) @ R) @ s["kp_frame"].T
        )
        nodes, _ = self.hand.encode(self.fk.keypoints(q))
        hd = self.hand.decode(hand_query, nodes)[1] / 0.8
        # The last 20 distances are four contact samples on each of five fingers.
        sd, pd = distance[:, :-20], distance[:, -20:].reshape(len(q), 5, 4)
        margin = s["palm"] * 0.0015 + (1 - s["palm"]) * 0.001
        penetration = torch.topk(
            torch.relu((margin - sd) / 0.004).square(), 32, dim=1
        ).values.mean(1)
        floor = torch.topk(
            torch.relu((s["table"] + 0.004 - world[:, :, 2]) / 0.004).square(),
            32,
            dim=1,
        ).values.mean(1)
        # Penalize the two smallest contact gaps per finger and emphasize the thumb.
        each = (
            torch.relu((pd - 0.0003) / 0.02).square().sort(-1).values[:, :, :2].mean(-1)
        )
        # Encourage each distal link to make contact, including its curved tip.
        tips = sd[:, s["distal_indices"]]
        near = tips.abs().topk(3, dim=-1, largest=False).values
        contact = (near / 0.005).square().mean((1, 2)) + 0.15 * (
            each.mean(1) + each[:, 2]
        )
        centers = wp[:, :20].reshape(len(q), 5, 4, 3).mean(2)
        thumb = centers[:, 2]
        fingers = centers[:, [0, 1, 3, 4]].mean(1)
        # Keep the palm close to the tail as the fingers curl around the body.
        palm_distances = sd.masked_fill(s["palm"] == 0, torch.inf)
        palm_gap = palm_distances.topk(5, dim=1, largest=False).values.mean(1)
        palm_reach = ((palm_gap - 0.003) / 0.008).square()
        center = ((0.5 * (thumb + fingers) - self.target) / 0.03).square().mean(1)
        opposition = torch.relu(
            ((thumb - self.target) * (fingers - self.target)).sum(1) / 0.025**2
        ).square()
        # The thumb and the four fingers wrap opposite sides of the torso.
        local = (centers - self.target) @ self.rotation
        # Pad order is pinky, ring, thumb, index, middle.
        sides = local.new_tensor([-1.0, -1.0, 1.0, -1.0, -1.0])
        wrap = torch.relu((0.028 - local[:, :, 1] * sides) / 0.02).square().mean(1)
        height = (local[:, :, 2].mean(1) / 0.03).square()
        prior = (
            0.02 * (q - self.qseed).square().mean(1)
            + 0.03 * ((t - self.tseed) / 0.04).square().mean(1)
            + 0.02 * v.square().mean(1)
        )
        # Evaluate duck samples in the moving hand field for the reverse contact term.
        hand_contact = (
            torch.topk(hd.abs(), 3, dim=1, largest=False).values.square().mean(1)
            / 0.02**2
        )
        hand_penetration = torch.topk(
            torch.relu(-hd / 0.004).square(), 16, dim=1
        ).values.mean(1)
        total = (
            8 * contact
            + 80 * penetration
            + 80 * floor
            + palm_reach
            + 1.5 * center
            + 2 * opposition
            + 0.5 * height
            + 2 * wrap
            + prior
            + hand_contact
            + 80 * hand_penetration
        )
        geometry = 8 * contact + 80 * penetration + hand_contact + 80 * hand_penetration
        return total, {
            "contact": contact,
            "distal_mean_abs_distance_m": near.mean((1, 2)),
            "penetration": penetration,
            "hand_penetration": hand_penetration,
            "floor": floor,
            "palm_gap_m": palm_gap,
            "geometry": geometry,
            "object_max_penetration_m": torch.relu(-sd).max(1).values,
            "hand_max_penetration_m": torch.relu(-hd).max(1).values,
            "pad_mean_nearest2_abs_distance_m": pd.abs()
            .sort(-1)
            .values[:, :, :2]
            .mean((1, 2)),
        }

    @torch.no_grad()
    def clamp(self, pose):
        pose[:, :12].clamp_(self.scene["low"], self.scene["high"])
        # Bound wrist motion behind the tail, with the palm facing the bill.
        wrist = (pose[:, 12:15] - self.target) @ self.rotation
        wrist[:, 0].clamp_(-0.145, -0.070)
        wrist[:, 1].clamp_(0.050, 0.115)
        wrist[:, 2].clamp_(0.0, 0.040)
        pose[:, 12:15] = wrist @ self.rotation.T + self.target
        pose[:, 15:].clamp_(-0.2, 0.2)
        # Project the lowest sampled hand point above the table after each update.
        _, surface, _ = self.geometry(pose)
        lowest = surface[:, :, 2].amin(dim=1)
        pose[:, 14] += (self.scene["table"] + 0.002 - lowest).clamp_min(0)

    def solve(self, progress=None):
        """Run 360 pose updates and select the lowest final loss across four starts."""
        pose = self.initial.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([pose], lr=0.015)
        # Apply step scales after Adam to preserve the relative pose update sizes.
        scale = pose.new_tensor([1.0] * 12 + [0.04] * 3 + [0.2] * 3)
        trajectory = [pose.detach().clone()]
        history = []
        for step in range(STEPS):
            opt.zero_grad(set_to_none=True)
            loss, _ = self.loss(pose)
            loss.sum().backward()
            if not torch.isfinite(loss).all() or not torch.isfinite(pose.grad).all():
                raise FloatingPointError(
                    f"Non-finite objective or gradient at step {step}"
                )
            history.append(loss.detach())
            before = trajectory[-1]
            opt.step()
            with torch.no_grad():
                pose.copy_(before + (pose - before) * scale)
                self.clamp(pose)
                trajectory.append(pose.detach().clone())
            if progress and step % 30 == 0:
                progress(step, loss.detach())
        with torch.no_grad():
            final, terms = self.loss(pose)
            if not final.isfinite().all():
                raise FloatingPointError("Non-finite terminal loss")
            history.append(final)
            if progress:
                progress(STEPS, final)
            return {
                "poses": torch.stack(trajectory),
                "losses": torch.stack(history),
                "selected": int(final.argmin()),
                "terms": terms,
            }
