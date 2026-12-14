"""XHand forward kinematics for field keypoints and surface samples."""

import torch


def rotation_exp(v):
    """Map a rotation vector in radians to SO(3) using Rodrigues' formula."""
    theta = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-12)
    x, y, z = v.unbind(-1)
    zero = x * 0
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(
        *v.shape[:-1], 3, 3
    )
    first = torch.sinc(theta / torch.pi)[..., None]
    second = (0.5 * torch.sinc(theta / (2 * torch.pi)).square())[..., None]
    return torch.eye(3, device=v.device, dtype=v.dtype) + first * K + second * (K @ K)


def frames(q, parents, joints, position, rotation, skew):
    """Compose local transforms in topological order, with wrist at index 0."""
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    rs = [eye.expand(len(q), 3, 3)]
    ts = [q.new_zeros(len(q), 3)]
    local = (
        eye
        + q.sin()[..., None, None] * skew
        + (1 - q.cos())[..., None, None] * (skew @ skew)
    )
    for i, (parent, j) in enumerate(zip(parents, joints)):
        pr = rs[parent]
        ts.append((pr @ position[i, :, None]).squeeze(-1) + ts[parent])
        rs.append(pr @ (rotation[i] @ local[:, j]))
    return torch.stack(rs, 1), torch.stack(ts, 1)


def transform_points(rot, trans, owners, offsets):
    return torch.einsum("bnij,nj->bni", rot[:, owners], offsets) + trans[:, owners]


class XHand:
    def __init__(self, scene):
        self.s = scene
        self.parents = [p + 1 for p in scene["kp_parents"]]
        self.tips = [t + 1 for t in scene["tips"]]
        # Reorder body-indexed rotation generators to match the joint vector.
        self.skew = scene["skew"][torch.argsort(torch.tensor(scene["joints"]))]

    def keypoints(self, q):
        """Map joint angles to the 18 keypoints in the normalized hand frame."""
        s = self.s
        r, t = frames(
            q, self.parents, range(12), s["kp_pos"], s["kp_rot"], s["kp_skew"]
        )
        tips = transform_points(r, t, self.tips, s["tip_offsets"])
        return (torch.cat((t, tips), 1) @ s["kp_frame"].T) * 0.8

    def surface(self, q):
        """Return surface and fingertip samples in meters relative to the wrist."""
        s = self.s
        r, t = frames(
            q, s["parents"], s["joints"], s["position"], s["rotation"], self.skew
        )
        return (
            transform_points(r, t, s["owners"], s["samples"]),
            transform_points(r, t, s["pad_owners"], s["pads"]),
        )
