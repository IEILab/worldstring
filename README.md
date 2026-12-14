# WorldString: Differentiable Neural Objects from Geometry to Action

[Project page](https://ieilab.github.io/neural-object/) · [Models and validation](docs/VALIDATION.md) · [Examples](examples/)

WorldString represents an object's geometry as a function of its keypoints. Given a pose, you can query occupancy, signed distance and surface normals, extract a mesh, or differentiate distances with respect to the pose.

This repository includes **three shared reconstruction models**, **22 motion clips** and an **XHand grasp optimization** example with separate hand and object models. All five models and their example inputs ship with the Python package. Inference runs offline.

![WorldString project overview showing XHand as a point cloud and an SDF surface, then zooming out to 50 paired object views](docs/worldstring.gif)

## Quick start

Use Python 3.10 or later. From the repository root, create a virtual environment and reconstruct a laptop on the CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
python examples/01_articulated.py
```

Open `outputs/laptop.obj` in a mesh viewer. The companion file `outputs/laptop.npz` contains sampled mesh vertices (`points`), signed distances (`sdf`), occupancy probabilities (`occupancy`) and unit normals (`normals`).

## Reconstruct a motion sequence

Each clip contains 30 ordered poses. The scripts reconstruct each pose independently, so mesh topology can change between frames.

| Model | Clips | Example IDs |
| --- | ---: | --- |
| Articulated | 10 | `laptop`, `pliers`, `cabinet`, `book`, `microwave`, `treasurebox`, `globe`, `rubikscube`, `partnet_dishwasher_11622`, `partnet_faucet_1370` |
| Skinned · SMAL | 5 | `felidae`, `canidae`, `equidae`, `bovidae`, `hippopotamidae` |
| Skinned · SMPL | 2 | `human_female`, `human_male` |
| Soft | 5 | `051-cube`, `001-rope`, `008-pink-cloth`, `056-makeup-sponge`, `125-rabbit` |

```bash
python examples/01_articulated.py --list
python examples/01_articulated.py --example laptop --frame 15
python examples/02_skinned.py --example equidae --sequence
python examples/03_soft.py --example 125-rabbit --sequence
```

By default, each script exports frame 0. Use `--frame` or `--sequence` to write numbered files such as `outputs/laptop/015.obj` and `outputs/laptop/015.npz`. Use `--out` to change the output directory.

Mesh extraction uses the 0.5 occupancy surface on a 48³ grid by default. Increase `--resolution` for thin parts. To extract the zero level set of the signed distance field (SDF), use `--surface sdf`. The reconstruction and grasp scripts accept `--device cuda` with a CUDA-enabled PyTorch installation.

To export all 660 frames at preview resolution, run

```bash
for script in examples/0[123]_*.py; do
    python "$script" --example all --sequence --resolution 32 --out outputs/preview
done
```

## Query a field in Python

Encode a pose once and reuse its state for multiple queries. Encode the pose again whenever the keypoints or shape change.

```python
import torch
import worldstring as ws

model = ws.load_model("articulated")
sample = ws.load_example("laptop", frame=15)
state = model.encode(**sample)
xyz = torch.tensor([[0., 0., 0.], [0.1, 0.2, 0.1]])
pred = model.query(state, xyz, normals=True)
print(pred.sdf, pred.occupancy, pred.normals)
mesh = model.extract_mesh(state, resolution=48, surface="sdf")
mesh.export("laptop.obj")
```

Keypoints and query points use the same normalized XYZ frame. The mesh grid spans `[-0.5, 0.5]³`. Signed distances are negative inside the surface. To convert a distance to meters, multiply it by the physical side length of the normalized cube in meters.

| Model ID | Inputs to `encode` |
| --- | --- |
| `articulated` | Ordered keypoints and an `object_id` from 100 known objects |
| `skinned` | 41 keypoints and 41 SMAL coefficients, or 30 keypoints and 10 SMPL coefficients. Pass the coefficients as `betas`. |
| `soft` | Ordered keypoints and an `object_id` from 30 known objects |
| `xhand` | 18 hand keypoints |
| `duck` | One object keypoint |

For articulated and soft objects, `model.objects[i]` gives the object ID and `model.mask[i].sum()` gives its keypoint count. Keypoint order must match the object's descriptor rows. Use `ws.list_examples("soft")` to list the bundled clips and `ws.load_sequence("125-rabbit")` to get a tuple of per-frame inputs.

With `N` query points, `pred.sdf` and `pred.occupancy` each have shape `[N]`. The positive class represents occupancy for shared models and a narrow surface band for XHand and the duck. For those two models, use the SDF sign to distinguish inside from outside.

Keep autograd enabled when requesting normals. The following example computes both a surface normal and the sensitivity of a fixed query point's distance to each laptop keypoint.

```bash
python examples/04_differentiable_query.py
```

## Optimize an XHand grasp

```bash
python examples/05_grasp_optimization.py
```

![Side and top views of the XHand grasp from behind the duck, with loss curves for four starts](docs/grasp.png)

XHand starts behind the tail with its palm facing the duck’s bill. The palm moves toward the tail as the thumb and four fingers close around opposite sides of the body.

The solver optimizes four hand poses for 360 Adam steps while keeping both neural fields frozen. It evaluates hand samples in the duck field and duck samples in the hand field. Gradients flow through forward kinematics to the hand joints and wrist pose. The objective combines contact, penetration, table clearance, finger placement and a pose prior. The solver selects the pose with the lowest final loss.

| File in `outputs/grasp/` | Contents |
| --- | --- |
| `trajectory.npz` | `poses[361, 4, 18]` and `losses[361, 4]` including the initial state, plus the zero-based index `selected` |
| `summary.json` | Joint order, selected pose, initial and final losses, and contact diagnostics |
| `grasp.png` | Side and top views of the selected grasp and all four loss curves |

Each pose contains 12 joint angles in radians, wrist translation in meters and a rotation vector in radians. The wrist rotation is `exp(v) @ home`. Trajectory entries are optimization steps. The example evaluates geometry only. It does not simulate lifting or produce robot control commands.

## Tests

```bash
python -m pytest -q
```

See [Models and validation](docs/VALIDATION.md) for the input conventions, numerical checks and reference grasp losses.
