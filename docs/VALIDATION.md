# Models and validation

## Model files

The five files in `src/worldstring/weights/` contain frozen network parameters and the conditioning data needed for inference. Load a field by passing its name without the `.pt` suffix to `worldstring.load_model`.

| File | Geometry and conditioning |
| --- | --- |
| `articulated.pt` | The descriptor table covers 100 objects with 408 features per keypoint. |
| `skinned.pt` | Shared field for SMAL animals and SMPL humans. The number of shape coefficients selects the body model. |
| `soft.pt` | Shared field for 30 deformable objects with 813 features per keypoint. A rigid alignment maps the keypoints and queries to the descriptor frame. |
| `xhand.pt` | Pose-dependent hand field conditioned on 18 keypoints from forward kinematics. |
| `duck.pt` | Object field conditioned on a single keypoint in the duck's local coordinate frame. |

All reference values below use the bundled model files. Paths beginning with `assets/` are relative to `src/worldstring/`.

## Motion clips

The [example catalog](../README.md#reconstruct-a-motion-sequence) shows frame 0 of each clip at 48³ resolution. Each object has its own viewing angle and display scale. The input file `assets/sequences.pt` stores 30 ordered keypoint arrays per clip, together with an object ID or a fixed shape vector.

**Articulated objects.** Eight RBO objects and two PartNet objects move through smooth joint sweeps within their joint limits. At each step, forward kinematics maps local keypoint anchors into the canonical object frame.

**Skinned bodies.** Each of the five SMAL families and two SMPL body categories uses one identity. The shape and normalization parameters come from test identity 070 for Felidae and 000 for the other categories. The animal motions combine limb, head and tail movements. The human motions combine arm, leg and torso movements. The last eight SMAL keypoints and last six SMPL keypoints are surface landmarks.

**Soft objects.** Each clip follows 30 consecutive frames from one Deform360 episode in source-frame order. These demonstration windows can cross dataset split boundaries. Use separate held-out sequences for benchmark evaluation.

| Object | Episode | Source frames, inclusive |
| --- | ---: | ---: |
| `051-cube` | 6 | 228–257 |
| `001-rope` | 4 | 142–171 |
| `008-pink-cloth` | 3 | 127–156 |
| `056-makeup-sponge` | 3 | 176–205 |
| `125-rabbit` | 4 | 233–262 |

## Numerical checks

The reference results use Python 3.12 and PyTorch 2.14.1 on an Apple Silicon CPU. Run the tests from the repository root after [installation](../README.md#quick-start).

```bash
python -m pytest -q
```

| Check | What the tests cover |
| --- | --- |
| Field queries | Compare logits, signed distances and spatial gradients with 64 reference queries per case for six cases. Check the direction of the normals and gradients with respect to keypoints. |
| Motion clips | Check all 30 inputs in each clip for shape, range and distinct poses. Query the same points at frames 0, 15 and 29. |
| Mesh extraction | Extract a soft object's SDF surface and write a triangle mesh in OBJ format. |
| Grasp objective | Compare hand keypoints and surface samples with reference positions. Check pose gradients, wrist position behind the tail, palm direction, thumb opposition, table clearance and terminal losses. |

The largest absolute SDF difference across the 384 reference queries was approximately 7.1 × 10⁻⁷ in normalized units.

The [full sequence export](../README.md#reconstruct-a-motion-sequence) runs separately from the tests. All 660 frames were exported at 32³ and all 22 first frames at 48³. Checks on the exported files covered vertex bounds, face indices, sampled vertex correspondence, finite distances, probability range and unit normals. Thin features can have gaps at low grid resolutions.

## Grasp optimization

`assets/examples.pt` contains standalone XHand and duck inputs. The optimizer reads kinematics, contact samples and four initial poses from `assets/duck_scene.pt`. Each finger has four pad samples. The solver also evaluates the three closest surface samples on each distal link. The renderer uses the denser point set in `assets/surfaces.pt`.

The duck's local +X axis points from the tail toward the bill, and +Z points up. The wrist starts behind the tail with the palm facing +X. The solver bounds wrist translation in this frame and encourages the thumb and the four fingers to close on opposite sides of the duck. The top view shows this wrap. The side view shows how the hand approaches the body.

```bash
python examples/05_grasp_optimization.py
```

Compare `initial_losses` and `final_losses` in `outputs/grasp/summary.json` with the following CPU results. Exact values may vary by device and library version.

| Starting pose | Initial loss | Loss after 360 steps |
| --- | ---: | ---: |
| 1 | 1609.6838 | 4.929361 |
| **2** | **1230.4243** | **3.876609** |
| 3 | 2035.0658 | 7.999271 |
| 4 | 1669.1442 | 4.467354 |

Starting pose 2 has the lowest final loss, so `selected_index` is `1`. The loss measures geometric agreement under the two learned fields. It does not establish force closure or physical grasp stability.
