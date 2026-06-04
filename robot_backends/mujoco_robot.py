import json
import math
import os
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np
import open3d as o3d
import torch


class MuJoCoRobot:
    """MuJoCo-backed robot for FK, mesh point-cloud sampling, and keypoint export."""

    def __init__(
        self,
        xml_path: str,
        joint_safety_scalar: float = 0.9,
        root_scale: float = 1.0,
        home_keyframe: int = 0,
    ) -> None:
        self.xml_path = os.path.abspath(xml_path)
        self.asset_dir = os.path.dirname(self.xml_path)
        self.joint_safety_scalar = joint_safety_scalar
        self.root_scale = root_scale
        self.home_keyframe = home_keyframe

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self.reset_to_home()

        self.movable_joints = self._collect_movable_joints()
        self._child_body_count = self._compute_child_body_counts()

    def reset_to_home(self) -> None:
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_keyframe)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def _collect_movable_joints(self) -> List[Dict[str, Any]]:
        joints: List[Dict[str, Any]] = []
        for joint_id in range(self.model.njnt):
            joint_type = self.model.jnt_type[joint_id]
            if joint_type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            if joint_type not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                continue

            lo, hi = self.model.jnt_range[joint_id]
            if lo >= hi:
                lo, hi = -math.pi, math.pi
            span = hi - lo
            safe_lo = lo + (1 - self.joint_safety_scalar) * span / 2
            safe_hi = hi - (1 - self.joint_safety_scalar) * span / 2
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            qadr = int(self.model.jnt_qposadr[joint_id])
            current_value = float(self.data.qpos[qadr])
            joints.append(
                {
                    "id": joint_id,
                    "qpos_adr": qadr,
                    "name": name or f"joint_{joint_id}",
                    "low": round(float(safe_lo), 2),
                    "high": round(float(safe_hi), 2),
                    "initial": round(float(np.clip(current_value, safe_lo, safe_hi)), 2),
                }
            )
        return joints

    def _compute_child_body_counts(self) -> Dict[int, int]:
        counts = {body_id: 0 for body_id in range(1, self.model.nbody)}
        for body_id in range(2, self.model.nbody):
            parent_id = int(self.model.body_parentid[body_id])
            if parent_id in counts:
                counts[parent_id] += 1
        return counts

    def get_initial_joint_values(self) -> Dict[str, float]:
        values: Dict[str, float] = {}
        for joint in self.movable_joints:
            values[joint["name"]] = float(self.data.qpos[joint["qpos_adr"]])
        return values

    @staticmethod
    def parse_joint_state_json(path: str) -> Dict[str, float]:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        raw_joints = payload.get("joints", payload)
        return {
            name: float(value)
            for name, value in raw_joints.items()
            if name != "null" and isinstance(value, (int, float))
        }

    def apply_joint_state_json(self, path: str) -> Dict[str, float]:
        """Reset base pose, apply recorded leg joints, and refresh slider defaults."""
        self.reset_to_home()
        joint_values = self.parse_joint_state_json(path)
        self.set_joint_values(joint_values)
        for joint in self.movable_joints:
            joint["initial"] = round(float(self.data.qpos[joint["qpos_adr"]]), 2)
        return self.get_initial_joint_values()

    def get_slider_values(self) -> List[float]:
        return [round(float(self.data.qpos[joint["qpos_adr"]]), 2) for joint in self.movable_joints]

    def set_joint_values(self, joint_values: Dict[str, float]) -> None:
        for joint in self.movable_joints:
            value = float(joint_values.get(joint["name"], self.data.qpos[joint["qpos_adr"]]))
            self.data.qpos[joint["qpos_adr"]] = value
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _body_to_link_idx(body_id: int) -> int:
        if body_id == 1:
            return -1
        return body_id - 2

    def _body_transform(self, body_id: int) -> np.ndarray:
        xmat = self.data.xmat[body_id].reshape(3, 3)
        xpos = self.data.xpos[body_id]
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = xmat
        transform[:3, 3] = xpos
        return transform

    def gather_link_data(self) -> Dict[int, Dict[str, Any]]:
        link_data: Dict[int, Dict[str, Any]] = {}
        for body_id in range(1, self.model.nbody):
            link_data[self._body_to_link_idx(body_id)] = {"T": self._body_transform(body_id)}
        return link_data

    def get_leaf_link_indices(self) -> List[int]:
        return sorted(
            self._body_to_link_idx(body_id)
            for body_id, child_count in self._child_body_count.items()
            if child_count == 0
        )

    def build_world_meshes_by_link(
        self,
        link_data: Dict[int, Dict[str, Any]],
    ) -> Tuple[List[o3d.geometry.TriangleMesh], Dict[int, o3d.geometry.TriangleMesh]]:
        all_world_meshes: List[o3d.geometry.TriangleMesh] = []
        link_meshes_world: Dict[int, o3d.geometry.TriangleMesh] = {}

        for geom_id in range(self.model.ngeom):
            if self.model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if self.model.geom_group[geom_id] != 2:
                continue

            mesh_id = int(self.model.geom_dataid[geom_id])
            vert_start = int(self.model.mesh_vertadr[mesh_id])
            vert_count = int(self.model.mesh_vertnum[mesh_id])
            face_start = int(self.model.mesh_faceadr[mesh_id])
            face_count = int(self.model.mesh_facenum[mesh_id])

            vertices = self.model.mesh_vert[vert_start : vert_start + vert_count].copy()
            faces = self.model.mesh_face[face_start : face_start + face_count].copy()

            geom_xmat = self.data.geom_xmat[geom_id].reshape(3, 3)
            geom_xpos = self.data.geom_xpos[geom_id]
            world_vertices = vertices @ geom_xmat.T + geom_xpos

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(world_vertices)
            mesh.triangles = o3d.utility.Vector3iVector(faces)

            body_id = int(self.model.geom_bodyid[geom_id])
            link_idx = self._body_to_link_idx(body_id)

            link_meshes_world.setdefault(link_idx, o3d.geometry.TriangleMesh())
            link_meshes_world[link_idx] += mesh
            all_world_meshes.append(mesh)

        return all_world_meshes, link_meshes_world

    def apply_root_scale(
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
            if "pos" in data:
                data["pos"] = data["pos"] * self.root_scale
            else:
                data["pos"] = scaled_T[:3, 3].copy()

    @staticmethod
    def apply_frame_conversion(
        link_data: Dict[int, Dict[str, Any]],
        meshes: List[o3d.geometry.TriangleMesh],
        link_meshes_world: Dict[int, o3d.geometry.TriangleMesh],
        convert_to_y_up: bool,
    ) -> None:
        if not convert_to_y_up:
            for link_idx in link_data:
                link_data[link_idx]["pos"] = link_data[link_idx]["T"][:3, 3].copy()
                link_data[link_idx]["rotation"] = link_data[link_idx]["T"][:3, :3].copy()
            return

        transform = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        for mesh in meshes:
            mesh.transform(transform)
        for mesh in link_meshes_world.values():
            mesh.transform(transform)

        for link_idx in link_data:
            link_data[link_idx]["T"] = transform @ link_data[link_idx]["T"]
            link_data[link_idx]["pos"] = link_data[link_idx]["T"][:3, 3].copy()
            link_data[link_idx]["rotation"] = link_data[link_idx]["T"][:3, :3].copy()

    @staticmethod
    def build_keypoints(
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
    ) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]], torch.Tensor]:
        self.set_joint_values(joint_values)

        link_data = self.gather_link_data()
        all_world_meshes, link_meshes_world = self.build_world_meshes_by_link(link_data)
        self.apply_frame_conversion(link_data, all_world_meshes, link_meshes_world, convert_to_y_up)
        self.apply_root_scale(link_data, all_world_meshes, link_meshes_world)

        leaf_link_indices = self.get_leaf_link_indices()
        keypoints = self.build_keypoints(link_data, link_meshes_world, leaf_link_indices)

        points = np.empty((0, 3), dtype=np.float32)
        if all_world_meshes:
            combined_mesh = sum(all_world_meshes, o3d.geometry.TriangleMesh())
            if not combined_mesh.is_empty():
                pcd = combined_mesh.sample_points_uniformly(point_cloud_samples)
                points = np.asarray(pcd.points, dtype=np.float32)

        for link_idx in link_data:
            link_data[link_idx]["T"] = torch.from_numpy(link_data[link_idx]["T"]).float()
            link_data[link_idx]["pos"] = torch.from_numpy(link_data[link_idx]["pos"]).float()
            link_data[link_idx]["rotation"] = torch.from_numpy(link_data[link_idx]["rotation"]).float()

        return points, link_data, keypoints
