"""Regression checks for field values, gradients, mesh export and grasp geometry."""

from pathlib import Path

import pytest
import torch

import worldstring as ws
from worldstring.grasp import DuckGrasp

REFERENCE = torch.load(
    Path(__file__).with_name("reference.pt"), map_location="cpu", weights_only=True
)
CASES = [
    ("articulated", "laptop"),
    ("skinned", "felidae"),
    ("skinned", "human_female"),
    ("soft", "051-cube"),
    ("xhand", "xhand"),
    ("duck", "duck"),
]


@pytest.mark.parametrize("family,name", CASES)
def test_field(family, name):
    ref = REFERENCE["fields"][name]
    model = ws.load_model(family)
    inputs = (
        REFERENCE["inputs"][name]
        if name in REFERENCE["inputs"]
        else ws.load_example(name)
    )
    kp = inputs["keypoints"].requires_grad_()
    state = model.encode(**inputs)
    q = ref["points"].clone().requires_grad_()
    pred = model.query(state, q, normals=True, chunk_size=31)
    assert pred.logits.shape == (64, 2)
    assert pred.occupancy.shape == pred.sdf.shape == (64,)
    torch.testing.assert_close(pred.logits, ref["logits"], atol=0.002, rtol=0.0001)
    torch.testing.assert_close(pred.sdf, ref["sdf"], atol=3e-6, rtol=1e-5)
    g, h = torch.autograd.grad(pred.sdf.sum(), (q, kp))
    torch.testing.assert_close(g, ref["gradient"], atol=3e-4, rtol=0.0002)
    torch.testing.assert_close(pred.normals, torch.nn.functional.normalize(g, dim=-1))
    assert h.isfinite().all() and h.norm() > 0
    if "kp_grad" in ref:
        torch.testing.assert_close(h, ref["kp_grad"], atol=0.0004, rtol=0.0003)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_conditions():
    for family, n in [("articulated", 100), ("soft", 30)]:
        m = ws.load_model(family)
        assert len(set(m.objects)) == n and m.mask.shape == m.rows.shape[:2]
        assert m.rows.isfinite().all() and (m.mask.sum(1) > 1).all()
        with pytest.raises(ValueError):
            m.encode(torch.zeros(1, 3), object_id=m.objects[0])
    with pytest.raises(ValueError):
        ws.load_model("skinned").encode(torch.zeros(30, 3), betas=torch.zeros(41))


def test_mesh(tmp_path):
    m = ws.load_model("soft")
    state = m.encode(**ws.load_example("051-cube"))
    mesh = m.extract_mesh(state, 24, surface="sdf")
    assert len(mesh.faces) > 0 and mesh.faces.max() < len(mesh.vertices)
    mesh.export(tmp_path / "out.obj")
    assert (tmp_path / "out.obj").read_text().startswith("v ")


def test_fk_and_objective():
    problem = DuckGrasp()
    x = problem.initial.clone().requires_grad_()
    kp = problem.fk.keypoints(x[:, :12])
    hand, _ = problem.fk.surface(x[:, :12])
    torch.testing.assert_close(kp, REFERENCE["reference_kp"], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(
        hand, REFERENCE["reference_surface"], atol=2e-6, rtol=1e-5
    )
    loss, _ = problem.loss(x)
    (grad,) = torch.autograd.grad(loss.sum(), x)
    assert grad.isfinite().all() and (grad.norm(dim=1) > 0).all()
    final, _ = problem.loss(REFERENCE["terminal_poses"])
    torch.testing.assert_close(
        final,
        torch.tensor([4.9293613, 3.8766091, 7.9992714, 4.4673538]),
        atol=1e-3,
        rtol=0.0001,
    )
    assert all(
        not p.requires_grad and p.grad is None
        for net in [problem.duck, problem.hand]
        for p in net.parameters()
    )


def test_rear_grasp():
    """The palm faces the bill while the wrist stays behind the tail."""
    problem = DuckGrasp()
    scene = problem.scene
    initial = problem.initial
    final = REFERENCE["terminal_poses"]
    poses = torch.cat([initial, final])
    rotation, surface, pads = problem.geometry(poses)
    # Express the wrist and its local +X axis in the duck frame.
    wrist = (poses[:, 12:15] - scene["object_center"]) @ scene["object_rotation"]
    palm = rotation[:, :, 0] @ scene["object_rotation"]
    assert (wrist[:, 0] < scene["object_points"][:, 0].min()).all()
    assert (palm[:, 0] > 0.9).all()
    assert (wrist[4:, 0] > wrist[:4, 0]).all()
    assert surface[:, :, 2].min() > scene["table"]
    # The thumb opposes the other four digits across the duck's body.
    centers = pads[4:].reshape(4, 5, 4, 3).mean(2)
    sides = ((centers - scene["object_center"]) @ scene["object_rotation"])[:, :, 1]
    assert (sides[:, 2] > 0).all()
    assert (sides[:, [0, 1, 3, 4]] < 0).all()


def test_wrist_projection():
    """Project an off-axis update back into the rear approach region."""
    problem = DuckGrasp()
    scene = problem.scene
    poses = problem.initial.clone()
    poses[:, 12:15] = scene["object_center"]
    poses[:, 14] -= 0.1
    poses[:, 15:] = poses.new_tensor([0.6, 0.5, -0.4])
    problem.clamp(poses)
    rotation, hand, _ = problem.geometry(poses)
    wrist = (poses[:, 12:15] - scene["object_center"]) @ scene["object_rotation"]
    assert (wrist[:, 0] < scene["object_points"][:, 0].min()).all()
    assert ((rotation[:, :, 0] @ scene["object_rotation"])[:, 0] > 0.9).all()
    assert hand[:, :, 2].min() >= scene["table"] + 0.002 - 1e-6
