"""Optimize four XHand grasps of a duck for 360 steps and plot the best result."""

import argparse
import json
from pathlib import Path

import numpy as np

from worldstring.grasp import CANDIDATES, STEPS, DuckGrasp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for field queries and pose optimization (default: cpu).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/grasp"),
        help="Directory for the trajectory, summary and plot (default: outputs/grasp).",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scene = DuckGrasp(args.device)

    def progress(step, losses):
        print(
            f"{step:3d} / {STEPS}  " + "  ".join(f"{x:.4f}" for x in losses.tolist()),
            flush=True,
        )

    result = scene.solve(progress)
    loss = result["losses"].cpu().numpy()
    poses = result["poses"].cpu().numpy()
    idx = result["selected"]
    assert poses.shape == (STEPS + 1, CANDIDATES, 18)
    np.savez(args.out / "trajectory.npz", poses=poses, losses=loss, selected=idx)
    info = {
        "steps": STEPS,
        "candidates": CANDIDATES,
        "selected_index": idx,
        "initial_losses": loss[0].tolist(),
        "final_losses": loss[-1].tolist(),
        "joint_order": scene.scene["joint_names"],
        "pose": poses[-1, idx].tolist(),
        "final_terms": {k: v[idx].item() for k, v in result["terms"].items()},
    }
    (args.out / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Selected candidate {idx + 1} (index {idx}), terminal loss {loss[-1, idx]:.5f}"
    )
    from worldstring.visualize import plot_grasp

    plot_grasp(scene, poses, loss, idx, args.out / "grasp.png")


if __name__ == "__main__":
    main()
