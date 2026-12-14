"""Encode one object state, then reuse it for arbitrary spatial queries."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .network import Network

ROOT = Path(__file__).resolve().parent
FAMILIES = ("articulated", "skinned", "soft", "xhand", "duck")


def _sequences():
    return torch.load(
        ROOT / "assets/sequences.pt", map_location="cpu", weights_only=True
    )


def list_examples(family):
    """List the clip IDs for the articulated, skinned or soft field."""
    groups = _sequences()
    if family not in groups:
        raise ValueError(f"Choose a reconstruction family from {tuple(groups)}")
    return tuple(groups[family])


def load_sequence(name):
    """Return 30 ordered input dictionaries for Field.encode()."""
    for group in _sequences().values():
        if name in group:
            clip = group[name]
            keypoints = clip.pop("keypoints")
            return tuple(dict(keypoints=kp, **clip) for kp in keypoints)
    raise ValueError(
        f"Unknown reconstruction example: {name}. See list_examples(family)."
    )


def load_example(name, frame=0):
    """Return inputs for a zero-based clip frame or a static hand or duck pose."""
    if name in ("xhand", "duck"):
        if frame != 0:
            raise ValueError("Grasp inputs have only frame 0")
        samples = torch.load(
            ROOT / "assets/examples.pt", map_location="cpu", weights_only=True
        )
        return samples[name]
    clip = load_sequence(name)
    if not 0 <= frame < len(clip):
        raise ValueError(f"Frame must be in [0, {len(clip) - 1}]")
    return clip[frame]


@dataclass(frozen=True)
class State:
    """Encoded pose and optional alignment for queries on the same field."""

    nodes: torch.Tensor
    transform: tuple | None
    model: nn.Module


@dataclass(frozen=True)
class Prediction:
    """Class logits, signed distances and optional unit normals at query points."""

    logits: torch.Tensor
    sdf: torch.Tensor
    normals: torch.Tensor | None = None

    @property
    def occupancy(self):
        """Return the positive-class probability, a surface band for XHand and duck."""
        return self.logits.softmax(-1)[..., 1]


class Field(nn.Module):
    """A frozen field that supports gradients with respect to poses and points."""

    def __init__(self, family, data):
        super().__init__()
        self.family = family
        if data["family"] != family:
            raise ValueError("Checkpoint family mismatch")
        self.network = Network(family)
        self.network.load_state_dict(data["weights"], strict=True)
        self.objects = tuple(data.get("objects", ()))
        if self.objects:
            self.register_buffer("rows", data["static_rows"])
            self.register_buffer("mask", data["token_mask"])
        self.eval().requires_grad_(False)

    @property
    def device(self):
        return self.network.node_coords.device

    def encode(self, keypoints, *, object_id=None, betas=None):
        """Encode ordered [K, 3] keypoints in the normalized object frame.

        Articulated and soft fields use object_id to select descriptor rows.
        Skinned fields take 10 SMPL or 41 SMAL coefficients in betas.
        The hand and duck fields use keypoints alone.
        """
        kp = torch.as_tensor(keypoints, dtype=torch.float32, device=self.device)
        rows = None
        if self.objects:
            if object_id not in self.objects or betas is not None:
                raise ValueError(
                    "Provide an object_id from model.objects and omit betas"
                )
            index = self.objects.index(object_id)
            rows = self.rows[index, self.mask[index]]
            count = len(rows)
        elif self.family == "skinned":
            if betas is None or object_id is not None:
                raise ValueError("Supply SMPL or SMAL betas and omit object_id")
            betas = torch.as_tensor(betas, dtype=torch.float32, device=self.device)
            if betas.shape not in ((10,), (41,)) or not betas.isfinite().all():
                raise ValueError("Expected 10 SMPL or 41 SMAL coefficients")
            count = 30 if len(betas) == 10 else 41
            betas = betas[None]
        else:
            if betas is not None or object_id is not None:
                raise ValueError("This field takes only keypoints")
            count = 18 if self.family == "xhand" else 1
        if kp.shape != (count, 3) or not kp.isfinite().all():
            raise ValueError(f"Expected {count} finite XYZ keypoints")
        nodes, transform = self.network.encode(kp[None], rows=rows, betas=betas)
        return State(nodes, transform, self)

    def query(self, state, points, *, normals=False, chunk_size=4096):
        """Evaluate [N, 3] points in the same frame as the keypoints.

        With normals=True, enable autograd to compute normalized spatial SDF
        gradients. The returned normals are detached from the gradient graph.
        """
        if state.model is not self or state.nodes.device != self.device:
            raise ValueError("Re-encode the state on this field and device")
        p = torch.as_tensor(points, device=self.device, dtype=torch.float32)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0 or chunk_size < 1:
            raise ValueError("Expected nonempty [N,3] points and positive chunk_size")
        if normals and not torch.is_grad_enabled():
            raise ValueError("Computing normals requires autograd")
        if normals and not p.requires_grad:
            p = p.detach().requires_grad_()
        pairs = [
            self.network.decode(q[None], state.nodes, state.transform)
            for q in p.split(chunk_size)
        ]
        logits, sdf = (torch.cat(parts, dim=1)[0] for parts in zip(*pairs))
        unit = None
        if normals:
            (g,) = torch.autograd.grad(sdf.sum(), p, retain_graph=True)
            unit = F.normalize(g, dim=-1)
        return Prediction(logits, sdf, unit)

    @torch.no_grad()
    def extract_mesh(
        self, state, resolution=48, *, surface="occupancy", chunk_size=4096
    ):
        """Extract the 0.5 occupancy surface or zero SDF surface on a cubic grid."""
        from skimage.measure import marching_cubes

        from .mesh import Mesh

        if surface not in ("occupancy", "sdf") or resolution < 4 or chunk_size < 1:
            raise ValueError(
                "Use occupancy or sdf, resolution >= 4 and positive chunk_size"
            )
        n = resolution
        values = []
        for start in range(0, n**3, chunk_size):
            ids = torch.arange(start, min(start + chunk_size, n**3), device=self.device)
            xyz = (
                torch.stack((ids // (n * n), ids // n % n, ids % n), -1).float()
                / (n - 1)
                - 0.5
            )
            pred = self.query(state, xyz, chunk_size=chunk_size)
            values.append(
                (
                    pred.logits[:, 1] - pred.logits[:, 0]
                    if surface == "occupancy"
                    else -pred.sdf
                ).cpu()
            )
        grid = torch.cat(values).reshape(n, n, n).numpy()
        v, f, _, _ = marching_cubes(
            grid, level=0, gradient_direction="ascent", allow_degenerate=False
        )
        return Mesh(v / (n - 1) - 0.5, f)


def load_model(family, device="cpu", *, weights_dir=None):
    """Load a frozen FP32 field on the requested device.

    By default, use the bundled weights. To load a compatible file from
    another directory, place <family>.pt in weights_dir.
    """
    if family not in FAMILIES:
        raise ValueError(f"Choose one of {FAMILIES}")
    directory = ROOT / "weights" if weights_dir is None else Path(weights_dir)
    data = torch.load(directory / f"{family}.pt", map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        return Field(family, data).to(device)
