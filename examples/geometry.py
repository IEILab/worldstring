"""Single-frame and sequence export for the three shared fields."""

import argparse
from pathlib import Path

import numpy as np
import torch

import worldstring as ws


def export_frame(model, sample, path, resolution, surface):
    state = model.encode(**sample)
    mesh = model.extract_mesh(state, resolution, surface=surface)
    points = torch.tensor(mesh.vertices[:: max(1, len(mesh.vertices) // 512)])
    field = model.query(state, points, normals=True)
    mesh.export(path.with_suffix(".obj"))
    np.savez(
        path.with_suffix(".npz"),
        points=points.numpy(),
        sdf=field.sdf.detach().cpu().numpy(),
        occupancy=field.occupancy.detach().cpu().numpy(),
        normals=field.normals.cpu().numpy(),
    )
    return len(mesh.vertices), len(mesh.faces)


def run(family):
    names = ws.list_examples(family)
    parser = argparse.ArgumentParser(
        description=f"Reconstruct one frame or a full clip with the {family} model."
    )
    parser.add_argument(
        "--list", action="store_true", help="List available clips and exit."
    )
    parser.add_argument(
        "--example",
        choices=(*names, "all"),
        default=names[0],
        help="Clip ID or 'all' for the entire family (default: %(default)s).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--frame",
        type=int,
        choices=range(30),
        metavar="0-29",
        help="Zero-based frame index (default: 0).",
    )
    mode.add_argument(
        "--sequence", action="store_true", help="Export all 30 frames in order."
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cpu",
        help="Device for field queries (default: cpu).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=48,
        help="Grid samples per axis (default: 48).",
    )
    parser.add_argument(
        "--surface",
        choices=["occupancy", "sdf"],
        default="occupancy",
        help="Extract the 0.5 occupancy or zero SDF surface (default: occupancy).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Directory for OBJ meshes and NPZ samples (default: outputs).",
    )
    args = parser.parse_args()
    if args.list:
        print("\n".join(names))
        return
    model = ws.load_model(family, args.device)
    for name in names if args.example == "all" else (args.example,):
        clip = ws.load_sequence(name)
        indices = range(len(clip)) if args.sequence else (args.frame or 0,)
        numbered = args.sequence or args.frame is not None
        directory = args.out / name if numbered else args.out
        directory.mkdir(parents=True, exist_ok=True)
        for index in indices:
            path = directory / (f"{index:03d}" if numbered else name)
            vertices, faces = export_frame(
                model, clip[index], path, args.resolution, args.surface
            )
            print(
                f"{name} [{index:02d}]  {vertices} vertices  {faces} faces", flush=True
            )
        print(f"Mesh and field samples in {directory.resolve()}")
