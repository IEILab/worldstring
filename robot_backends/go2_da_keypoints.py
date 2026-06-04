"""MuJoCo mesh-vertex keypoints aligned with step2_gen_da_data_keypoint_z_filter.py."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import mujoco
import numpy as np
import open3d as o3d
import torch

NUM_KEYPOINTS = 3


def load_physical_bounds(bounds_path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(bounds_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    for min_key, max_key in (
        ("PHYSICAL_MIN", "PHYSICAL_MAX"),
        ("PHYSICS_MIN", "PHYSICS_MAX"),
    ):
        if min_key in payload and max_key in payload:
            return (
                np.asarray(payload[min_key], dtype=np.float64),
                np.asarray(payload[max_key], dtype=np.float64),
            )

    raise KeyError(
        f"Bounds file must contain PHYSICAL_MIN/PHYSICAL_MAX or PHYSICS_MIN/PHYSICS_MAX: {bounds_path}"
    )


def normalize_points(points_world: np.ndarray, physical_min: np.ndarray, physical_max: np.ndarray) -> np.ndarray:
    center = (physical_min + physical_max) / 2.0
    scale = 1.0 / np.max(physical_max - physical_min)
    return (points_world - center) * scale


def denormalize_points(points_norm: np.ndarray, physical_min: np.ndarray, physical_max: np.ndarray) -> np.ndarray:
    center = (physical_min + physical_max) / 2.0
    scale = 1.0 / np.max(physical_max - physical_min)
    return points_norm / scale + center


def T_from_pos_quat(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    rotation = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, quat_wxyz)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation.reshape(3, 3)
    transform[:3, 3] = pos
    return transform


@dataclass(frozen=True)
class KeypointBinding:
    body_id: int
    vertex_index: int  # -1 means use body origin for bodies without mesh


class MuJoCoMeshKeypointTracker:
    """Track fixed mesh vertices as normalized keypoints across poses."""

    def __init__(
        self,
        xml_path: str,
        init_state_path: str,
        bounds_path: str,
    ) -> None:
        if not os.path.exists(init_state_path):
            raise FileNotFoundError(f"Init state not found: {init_state_path}")
        if not os.path.exists(bounds_path):
            raise FileNotFoundError(f"Bounds file not found: {bounds_path}")

        self.xml_path = os.path.abspath(xml_path)
        self.physical_min, self.physical_max = load_physical_bounds(bounds_path)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)

        init_state = torch.load(init_state_path, weights_only=True)
        self.reference_keypoints = torch.stack(
            [init_state["fk_joints"][idx]["pos"].float() for idx in range(len(init_state["fk_joints"]))],
            dim=0,
        )
        init_joints = {
            name: float(value)
            for name, value in init_state["joints"].items()
            if name != "null" and isinstance(value, (int, float))
        }

        self.bindings = self._calibrate_bindings(init_joints, self.reference_keypoints)
        reproduced = self.compute_keypoints(init_joints)
        max_error = (reproduced - self.reference_keypoints).abs().max().item()
        print(
            f"[MuJoCoMeshKeypointTracker] {len(self.bindings)} vertex bindings, "
            f"bounds={bounds_path}, init repro error={max_error:.2e}"
        )

    def normalize_points(self, points_world: np.ndarray) -> np.ndarray:
        return normalize_points(points_world, self.physical_min, self.physical_max)

    def denormalize_points(self, points_norm: np.ndarray) -> np.ndarray:
        return denormalize_points(points_norm, self.physical_min, self.physical_max)

    def _set_joint_values(self, data: mujoco.MjData, joint_values: Dict[str, float]) -> None:
        for joint_name, joint_value in joint_values.items():
            if joint_name == "null":
                continue
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id == -1:
                continue
            data.qpos[self.model.jnt_qposadr[joint_id]] = joint_value

    def _build_link_meshes(self, data: mujoco.MjData) -> Dict[int, o3d.geometry.TriangleMesh]:
        link_meshes: Dict[int, o3d.geometry.TriangleMesh] = defaultdict(
            lambda: o3d.geometry.TriangleMesh()
        )
        for geom_id in range(self.model.ngeom):
            if self.model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if self.model.geom_group[geom_id] != 2:
                continue

            mesh_id = int(self.model.geom_dataid[geom_id])
            body_id = int(self.model.geom_bodyid[geom_id])
            vert_start = int(self.model.mesh_vertadr[mesh_id])
            vert_count = int(self.model.mesh_vertnum[mesh_id])
            face_start = int(self.model.mesh_faceadr[mesh_id])
            face_count = int(self.model.mesh_facenum[mesh_id])
            if vert_count == 0:
                continue

            vertices = self.model.mesh_vert[vert_start : vert_start + vert_count].copy()
            faces = self.model.mesh_face[face_start : face_start + face_count].copy()
            transform = T_from_pos_quat(data.xpos[body_id], data.xquat[body_id]) @ T_from_pos_quat(
                self.model.geom_pos[geom_id],
                self.model.geom_quat[geom_id],
            )

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(vertices)
            mesh.triangles = o3d.utility.Vector3iVector(faces)
            mesh.transform(transform)
            link_meshes[body_id] += mesh
        return link_meshes

    def _calibrate_bindings(
        self,
        joint_values: Dict[str, float],
        reference_keypoints: torch.Tensor,
    ) -> List[KeypointBinding]:
        """Bind each init keypoint to the nearest mesh vertex on its step2 split-order body."""
        data = mujoco.MjData(self.model)
        self._set_joint_values(data, joint_values)
        mujoco.mj_forward(self.model, data)
        link_meshes = self._build_link_meshes(data)

        bindings: List[KeypointBinding] = []
        keypoint_idx = 0
        reference = reference_keypoints.numpy()

        for body_id in range(self.model.nbody):
            if body_id in link_meshes:
                body_vertices = np.asarray(link_meshes[body_id].vertices, dtype=np.float64)
                normalized_vertices = self.normalize_points(body_vertices)
                for _ in range(NUM_KEYPOINTS):
                    target = reference[keypoint_idx]
                    distances = np.linalg.norm(normalized_vertices - target, axis=1)
                    vertex_index = int(np.argmin(distances))
                    bindings.append(KeypointBinding(body_id=body_id, vertex_index=vertex_index))
                    keypoint_idx += 1
            else:
                bindings.append(KeypointBinding(body_id=body_id, vertex_index=-1))
                keypoint_idx += 1

        if keypoint_idx != len(reference):
            raise RuntimeError(
                f"Reference keypoint count mismatch: expected {keypoint_idx}, got {len(reference)}"
            )
        return bindings

    def compute_keypoints(self, joint_values: Dict[str, float]) -> torch.Tensor:
        """Return normalized keypoints [N, 3] for model inference."""
        data = mujoco.MjData(self.model)
        self._set_joint_values(data, joint_values)
        mujoco.mj_forward(self.model, data)
        link_meshes = self._build_link_meshes(data)

        keypoints = []
        for binding in self.bindings:
            if binding.vertex_index == -1:
                position = self.normalize_points(data.xpos[binding.body_id].reshape(1, 3))[0]
            else:
                vertex = np.asarray(link_meshes[binding.body_id].vertices, dtype=np.float64)[
                    binding.vertex_index
                ]
                position = self.normalize_points(vertex.reshape(1, 3))[0]
            keypoints.append(position)

        return torch.from_numpy(np.stack(keypoints, axis=0)).float()

    def build_pose_record(self, joint_values: Dict[str, float], keypoints: torch.Tensor) -> Dict:
        joints = {"null": 0.0}
        joints.update({name: float(value) for name, value in joint_values.items() if name != "null"})
        return {
            "joints": joints,
            "keypoints": keypoints,
        }


Go2MeshKeypointTracker = MuJoCoMeshKeypointTracker
