from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import open3d as o3d
import pybullet as p
import pybullet_data
import torch


class XHandRobot:
    """PyBullet-backed xhand robot for FK, mesh sampling, and keypoint export."""

    def __init__(
        self,
        urdf_path: str,
        mesh_dir: str,
        joint_safety_scalar: float = 0.9,
        root_scale: float = 0.8,
    ) -> None:
        self.urdf_path = os.path.abspath(urdf_path)
        self.mesh_dir = os.path.abspath(mesh_dir)
        self.joint_safety_scalar = joint_safety_scalar
        self.root_scale = root_scale

        if not p.isConnected():
            p.connect(p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(0, 0, -9.81)

        self.robot_id = p.loadURDF(
            self.urdf_path,
            basePosition=[0, 0, 0],
            useFixedBase=True,
            flags=p.URDF_MERGE_FIXED_LINKS,
        )
        self.movable_joints = self._collect_movable_joints()

    def _collect_movable_joints(self) -> List[Dict[str, Any]]:
        joints: List[Dict[str, Any]] = []
        for joint_idx in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, joint_idx)
            joint_id, joint_name, joint_type = info[0], info[1].decode("utf-8"), info[2]
            if joint_type not in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
                continue

            lo, hi = info[8:10]
            if lo > hi:
                lo, hi = -math.pi, math.pi
            span = hi - lo
            safe_lo = lo + (1 - self.joint_safety_scalar) * span / 2
            safe_hi = hi - (1 - self.joint_safety_scalar) * span / 2
            initial_value = float(np.clip(0.0, safe_lo, safe_hi))
            joints.append(
                {
                    "id": joint_id,
                    "name": joint_name,
                    "low": round(float(safe_lo), 2),
                    "high": round(float(safe_hi), 2),
                    "initial": round(initial_value, 2),
                }
            )
        return joints

    def get_slider_values(self) -> List[float]:
        return [joint["initial"] for joint in self.movable_joints]

    def reset_to_initial(self) -> List[float]:
        for joint in self.movable_joints:
            p.resetJointState(self.robot_id, joint["id"], joint["initial"])
        p.stepSimulation()
        return self.get_slider_values()

    @staticmethod
    def _T_from_pos_quat(pos: List[float], quat_xyzw: List[float]) -> np.ndarray:
        rotation = np.array(p.getMatrixFromQuaternion(quat_xyzw), dtype=np.float64).reshape(3, 3)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = np.array(pos, dtype=np.float64)
        return transform

    def _gather_link_data(self) -> Dict[int, Dict[str, Any]]:
        link_data: Dict[int, Dict[str, Any]] = {}
        base_pos, base_quat = p.getBasePositionAndOrientation(self.robot_id)
        link_data[-1] = {"T": self._T_from_pos_quat(base_pos, base_quat)}
        for link_idx in range(p.getNumJoints(self.robot_id)):
            link_state = p.getLinkState(self.robot_id, link_idx, computeForwardKinematics=True)
            link_data[link_idx] = {"T": self._T_from_pos_quat(link_state[4], link_state[5])}
        return link_data

    def _get_leaf_link_indices(self) -> List[int]:
        num_joints = p.getNumJoints(self.robot_id)
        child_count = {idx: 0 for idx in range(num_joints)}
        for child_idx in range(num_joints):
            parent_idx = p.getJointInfo(self.robot_id, child_idx)[16]
            if parent_idx in child_count:
                child_count[parent_idx] += 1
        return sorted(idx for idx, count in child_count.items() if count == 0)

    def _resolve_mesh_path(self, raw_filename: str) -> str | None:
        if os.path.isabs(raw_filename) and os.path.exists(raw_filename):
            return raw_filename

        if raw_filename.startswith("package://"):
            rest = raw_filename[len("package://") :]
            after_package = rest.split("/", 1)[1] if "/" in rest else os.path.basename(rest)
            candidates = [
                os.path.join(self.mesh_dir, after_package),
                os.path.join(self.mesh_dir, os.path.basename(after_package)),
            ]
        else:
            candidates = [
                os.path.join(self.mesh_dir, raw_filename),
                os.path.join(self.mesh_dir, os.path.basename(raw_filename)),
            ]

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    @staticmethod
    def _load_mesh(path: str) -> o3d.geometry.TriangleMesh | None:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".dae":
            try:
                import trimesh

                trimesh_mesh = trimesh.load(path, force="mesh")
                if isinstance(trimesh_mesh, trimesh.Scene):
                    meshes = [
                        geom for geom in trimesh_mesh.geometry.values() if hasattr(geom, "faces")
                    ]
                    if not meshes:
                        return None
                    trimesh_mesh = trimesh.util.concatenate(meshes)
                if trimesh_mesh.vertices is None or trimesh_mesh.faces is None:
                    return None

                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(np.asarray(trimesh_mesh.vertices))
                mesh.triangles = o3d.utility.Vector3iVector(np.asarray(trimesh_mesh.faces))
                mesh.compute_vertex_normals()
                return mesh
            except Exception as exc:
                print(f"[warn] Trimesh failed to load {path}: {exc}")

        mesh = o3d.io.read_triangle_mesh(path)
        if mesh.is_empty():
            return None
        return mesh

    def _build_world_meshes_by_link(
        self,
        link_data: Dict[int, Dict[str, Any]],
    ) -> Tuple[List[o3d.geometry.TriangleMesh], Dict[int, o3d.geometry.TriangleMesh]]:
        all_world_meshes: List[o3d.geometry.TriangleMesh] = []
        link_meshes_world: Dict[int, o3d.geometry.TriangleMesh] = {}
        for visual in p.getVisualShapeData(self.robot_id):
            link_idx, geom_type, filename_bytes = visual[1], visual[2], visual[4]
            if geom_type != p.GEOM_MESH or not filename_bytes:
                continue

            resolved = self._resolve_mesh_path(filename_bytes.decode("utf-8"))
            if resolved is None:
                continue

            mesh = self._load_mesh(resolved)
            if mesh is None or mesh.is_empty():
                continue

            mesh_scale = (
                np.array(visual[9], dtype=np.float64)
                if len(visual) > 9 and isinstance(visual[9], (list, tuple)) and len(visual[9]) == 3
                else np.array([1.0, 1.0, 1.0], dtype=np.float64)
            )
            scale_matrix = np.eye(4, dtype=np.float64)
            scale_matrix[0, 0], scale_matrix[1, 1], scale_matrix[2, 2] = mesh_scale
            mesh.transform(scale_matrix)
            mesh.transform(link_data[link_idx]["T"] @ self._T_from_pos_quat(visual[5], visual[6]))

            link_meshes_world.setdefault(link_idx, o3d.geometry.TriangleMesh())
            link_meshes_world[link_idx] += mesh
            all_world_meshes.append(mesh)
        return all_world_meshes, link_meshes_world

    def _apply_root_scale(
        self,
        link_data: Dict[int, Dict[str, Any]],
        meshes: List[o3d.geometry.TriangleMesh],
        link_meshes_world: Dict[int, o3d.geometry.TriangleMesh],
    ) -> None:
        if abs(self.root_scale - 1.0) <= 1e-12:
            return

        scale_matrix = np.eye(4, dtype=np.float64)
        scale_matrix[0, 0] = scale_matrix[1, 1] = scale_matrix[2, 2] = self.root_scale
        for mesh in meshes:
            mesh.transform(scale_matrix)
        for mesh in link_meshes_world.values():
            mesh.transform(scale_matrix)

        for data in link_data.values():
            scaled_T = data["T"].copy()
            scaled_T[:3, 3] *= self.root_scale
            data["T"] = scaled_T
            data["pos"] = data["pos"] * self.root_scale

    @staticmethod
    def _build_keypoints(
        link_data: Dict[int, Dict[str, Any]],
        link_meshes_world: Dict[int, o3d.geometry.TriangleMesh],
        leaf_link_indices: List[int],
    ) -> torch.Tensor:
        sorted_link_indices = sorted(link_data.keys())
        base_keypoints = torch.stack(
            [torch.from_numpy(link_data[idx]["pos"]).float() for idx in sorted_link_indices],
            dim=0,
        )

        tip_keypoints = []
        for tip_idx in leaf_link_indices:
            if tip_idx not in link_data:
                continue

            tip_pos = link_data[tip_idx]["pos"]
            tip_mesh = link_meshes_world.get(tip_idx)
            if tip_mesh is not None and len(tip_mesh.vertices) > 0:
                verts = np.asarray(tip_mesh.vertices, dtype=np.float64)
                distances = np.sum((verts - tip_pos.reshape(1, 3)) ** 2, axis=1)
                tip_vertex = verts[int(np.argmax(distances))]
                tip_keypoints.append(torch.from_numpy(tip_vertex).float())
            else:
                tip_keypoints.append(torch.from_numpy(tip_pos).float())

        if not tip_keypoints:
            return base_keypoints
        return torch.cat([base_keypoints, torch.stack(tip_keypoints, dim=0)], dim=0)

    def generate_pose_data(
        self,
        joint_values: Dict[str, float],
        point_cloud_samples: int,
        convert_to_y_up: bool,
        pose_output_path: str,
    ) -> np.ndarray:
        for joint in self.movable_joints:
            value = joint_values.get(joint["name"], joint["initial"])
            p.resetJointState(self.robot_id, joint["id"], value)
        p.stepSimulation()

        link_data = self._gather_link_data()
        if convert_to_y_up:
            transform = np.array(
                [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
                dtype=np.float64,
            )
            for link_idx in link_data:
                link_data[link_idx]["T"] = transform @ link_data[link_idx]["T"]
                link_data[link_idx]["pos"] = link_data[link_idx]["T"][:3, 3].copy()
                link_data[link_idx]["rotation"] = link_data[link_idx]["T"][:3, :3].copy()
        else:
            for link_idx in link_data:
                link_data[link_idx]["pos"] = link_data[link_idx]["T"][:3, 3].copy()
                link_data[link_idx]["rotation"] = link_data[link_idx]["T"][:3, :3].copy()

        all_world_meshes, link_meshes_world = self._build_world_meshes_by_link(link_data)
        self._apply_root_scale(link_data, all_world_meshes, link_meshes_world)
        keypoints = self._build_keypoints(
            link_data,
            link_meshes_world,
            self._get_leaf_link_indices(),
        )

        points = np.empty((0, 3), dtype=np.float32)
        if all_world_meshes:
            combined_mesh = sum(all_world_meshes, o3d.geometry.TriangleMesh())
            if not combined_mesh.is_empty():
                pcd = combined_mesh.sample_points_uniformly(point_cloud_samples)
                points = np.asarray(pcd.points, dtype=np.float32)

        for key in link_data:
            link_data[key]["T"] = torch.from_numpy(link_data[key]["T"]).float()
            link_data[key]["pos"] = torch.from_numpy(link_data[key]["pos"]).float()
            link_data[key]["rotation"] = torch.from_numpy(link_data[key]["rotation"]).float()
        torch.save({"fk_joints": link_data, "keypoints": keypoints}, pose_output_path)
        return points
