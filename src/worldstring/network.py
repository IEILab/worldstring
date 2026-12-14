"""Frozen WorldString attention blocks and geometry decoders."""

import torch
import torch.nn.functional as F
from torch import nn

D = 128


class Block(nn.Module):
    """Single-head pre-norm attention. A missing context means self-attention."""

    def __init__(self, *, self_attention=False):
        super().__init__()
        if self_attention:
            self.to_qkv = nn.Linear(D, 3 * D)
        else:
            self.to_q = nn.Linear(D, D)
            self.to_kv = nn.Linear(D, 2 * D)
        self.to_out = nn.Linear(D, D)
        self.mlp = nn.Sequential(
            nn.Linear(D, 4 * D), nn.GELU(approximate="tanh"), nn.Linear(4 * D, D)
        )

    def forward(self, x, context=None):
        z = F.layer_norm(x, (D,), eps=1e-6)
        if context is None:
            q, k, v = self.to_qkv(z).chunk(3, -1)
        else:
            q = self.to_q(z)
            k, v = self.to_kv(F.layer_norm(context, (D,), eps=1e-6)).chunk(2, -1)
        h = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])
        x = x + self.to_out(h[:, 0])
        return x + self.mlp(F.layer_norm(x, (D,), eps=1e-6))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(D, 260)
        self.output_projection = nn.Linear(260, D)

    def forward(self, x):
        return self.output_projection(
            F.gelu(self.input_projection(F.layer_norm(x, (D,))))
        )


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.occupancy = nn.Linear(D, 2)
        self.sdf_linear = nn.Linear(D, 1)
        self.sdf_residual = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.occupancy(x), (self.sdf_linear(x) + self.sdf_residual(x)).squeeze(
            -1
        ) / 32


def interpolate(x, count, mode="nearest"):
    return F.interpolate(
        x.transpose(1, 2),
        size=count,
        mode=mode,
        align_corners=False if mode == "linear" else None,
    ).transpose(1, 2)


def align_soft(kp, mean):
    """Fit a proper rotation from the current keypoints to the descriptor frame."""
    x, y = kp.double(), (mean.double() + 0.5) * 256
    a, b = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    u, s, vh = torch.linalg.svd((x - a).transpose(1, 2) @ (y - b))
    sign = torch.linalg.det(u @ vh)
    diag = torch.stack((torch.ones_like(sign), torch.ones_like(sign), sign), -1)
    r = (u * diag[:, None]) @ vh
    degenerate = s[:, 1] <= s[:, 0].clamp_min(256.0**2) * 1e-10
    r = torch.where(
        degenerate[:, None, None], torch.eye(3, device=r.device, dtype=r.dtype), r
    )
    t = b - a @ r
    return (x @ r + t).float(), (r, t)


class Network(nn.Module):
    """A common decoder with family-specific conditioning and distance units."""

    def __init__(self, family):
        super().__init__()
        self.family = family
        self.single = family in ("xhand", "duck")
        self.register_buffer("freqs", torch.empty(21))
        self.register_buffer("node_coords", torch.empty(1024, 3))
        self.node_offset = nn.Parameter(torch.empty(1024, D))
        self.projection = nn.Parameter(torch.empty(D, D))
        if family == "skinned":
            self.joint_offsets = nn.ModuleList(nn.Embedding(256, D) for _ in range(2))
            self.beta_index_embs = nn.ModuleList(nn.Embedding(n, D) for n in (41, 10))
            self.beta_value_projs = nn.ModuleList(nn.Linear(1, D) for _ in range(2))
        else:
            self.joint_offset = nn.Embedding(256, D)
        if self.single:
            self.center_type_embedding = nn.Parameter(torch.empty(1, 1, D))
            self.center_mlp = nn.Sequential(nn.Linear(3, D), nn.GELU(), nn.Linear(D, D))
            self.output_proj = nn.Linear(D, 2)
            self.sdf_head = nn.Linear(D, 1)
            self.adapter = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1)
            )
        else:
            self.shape_attention = nn.ModuleList([Block()])
            self.output_proj = Readout()
        if family in ("articulated", "soft"):
            self.row_encoder = nn.Sequential(
                nn.Linear(408 if family == "articulated" else 813, D),
                nn.GELU(),
                nn.Linear(D, D),
            )
            self.query_residuals = nn.ModuleList(Residual() for _ in range(4))
        self.joint_attention = nn.ModuleList(Block() for _ in range(2))
        self.node_attention = nn.ModuleList(
            Block(self_attention=True) for _ in range(2)
        )
        self.spatial_attention = nn.ModuleList(Block() for _ in range(2))

    def fourier(self, xyz):
        angles = xyz.unsqueeze(-1) * self.freqs
        return F.pad(torch.cat((angles.sin(), angles.cos()), -1).flatten(-2), (0, 2))

    def positional(self, xyz):
        return self.fourier(xyz) @ self.projection

    def edges(self, kp, mean, shape):
        # Select the two nearest distinct reference positions, then encode
        # current offsets. Index selection is independent of the current pose.
        d = torch.cdist(mean, mean, compute_mode="donot_use_mm_for_euclid_dist")
        valid = d > 1e-6
        first = d.masked_fill(~valid, torch.inf).argmin(-1)
        valid = valid & (d[first] > 1e-6)
        second = d.masked_fill(~valid, torch.inf).argmin(-1)
        idx = torch.stack((first, second), -1)
        keep = torch.stack(
            (d[torch.arange(len(d), device=d.device), first] > 1e-6, valid.any(-1)), -1
        )
        delta = kp[:, idx] - kp[:, :, None]
        diff = self.fourier(delta) - self.fourier(torch.zeros_like(delta))
        return (shape[:, :, None] + diff @ self.projection)[:, keep]

    def encode(self, keypoints, *, rows=None, betas=None):
        """Encode a batch of poses with a common keypoint order and shape space."""
        # Map the normalized cube to the 256-unit positional encoding grid.
        kp = (keypoints + 0.5) * 256
        transform = None
        if self.single:
            joints = (
                interpolate(self.positional(kp - 0.5), 256) + self.joint_offset.weight
            )
            center = kp.new_zeros(len(kp), 1, 3)
            extra = (
                self.positional(center)
                + self.center_mlp(center)
                + self.center_type_embedding
            )
            joints = torch.cat((joints, extra), dim=1)
        elif self.family == "skinned":
            space = 0 if betas.shape[-1] == 41 else 1
            beta_tokens = self.beta_index_embs[space].weight + self.beta_value_projs[
                space
            ](betas[..., None])
            shape = interpolate(beta_tokens, 64, "linear")
            joints = (
                interpolate(self.positional(kp), 256) + self.joint_offsets[space].weight
            )
        else:
            if self.family == "soft":
                kp, transform = align_soft(kp, rows[None, :, :3])
            shape = self.row_encoder(rows)[None].expand(len(kp), -1, -1)
            joints = (
                interpolate(self.positional(kp) + shape, 256) + self.joint_offset.weight
            )
            joints = torch.cat((joints, self.edges(kp, rows[:, :3], shape)), 1)
        x = (self.node_offset + self.positional(self.node_coords))[None].expand(
            len(kp), -1, -1
        )
        if not self.single:
            x = self.shape_attention[0](x, shape)
        for block in self.joint_attention:
            x = block(x, joints)
        for block in self.node_attention:
            x = block(x)
        return x, transform

    def decode(self, points, nodes, transform=None):
        """Evaluate spatial queries and return distances in normalized units."""
        xyz = (points + 0.5) * 256
        if self.single:
            # The hand and duck fields index voxel centers from zero.
            xyz = xyz - 0.5
        if transform is not None:
            r, t = transform
            xyz = (xyz.double() @ r + t).float()
        x = self.positional(xyz)
        for block in self.spatial_attention:
            x = block(x, nodes)
        if self.single:
            return self.output_proj(x), (self.sdf_head(x) + self.adapter(x)).squeeze(
                -1
            ) * 0.6
        if hasattr(self, "query_residuals"):
            original = x
            for residual in self.query_residuals:
                x = x + residual(x)
            x = original + (x - original)
        return self.output_proj(x)
