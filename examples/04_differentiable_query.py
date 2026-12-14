"""Differentiate a signed distance with respect to laptop keypoints."""

import torch

import worldstring as ws

model = ws.load_model("articulated")
example = ws.load_example("laptop")
kp = example["keypoints"].requires_grad_()
state = model.encode(kp, object_id="laptop")
# Detach the query so gradients flow only through the encoded pose.
point = kp[0:1].detach().clone()
out = model.query(state, point, normals=True)
(grad,) = torch.autograd.grad(out.sdf.sum(), kp)
assert torch.isfinite(grad).all() and grad.norm() > 0
assert all(p.grad is None and not p.requires_grad for p in model.parameters())
print("Signed distance:", out.sdf.item())
print("Normal:", out.normals[0].tolist())
print("Keypoint gradient:", tuple(grad.shape), "norm:", grad.norm().item())
print("Most sensitive keypoint:", grad.norm(dim=1).argmax().item())
