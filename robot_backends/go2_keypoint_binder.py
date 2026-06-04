import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from robot_backends.mujoco_robot import MuJoCoRobot


class Go2KeypointBinder:
    """Propagate training-space keypoints from a reference init .da pose."""

    TRAINING_LINK_IDS = list(range(1, 14))

    def __init__(
        self,
        robot: MuJoCoRobot,
        init_state_path: str,
        convert_to_y_up: bool = True,
    ) -> None:
        if not os.path.exists(init_state_path):
            raise FileNotFoundError(f"Init state not found: {init_state_path}")

        self.robot = robot
        self.convert_to_y_up = convert_to_y_up
        self.init_state = torch.load(init_state_path, weights_only=True)
        self.ref_joints = self._parse_ref_joints(self.init_state["joints"])
        self.ref_fk = self.init_state["fk_joints"]
        self.num_keypoints = len(self.ref_fk)

        self.ref_keypoints = torch.stack(
            [self.ref_fk[idx]["pos"].float() for idx in range(self.num_keypoints)],
            dim=0,
        )
        self.ref_link_positions = {
            link_id: self.ref_fk[link_id]["pos"].float().numpy()
            for link_id in self.TRAINING_LINK_IDS
        }

        self.mj_to_training_link, self.ref_mj_link_positions = self._calibrate_link_map()
        self.keypoint_link_ids = self._assign_keypoints_to_links()

    @staticmethod
    def _parse_ref_joints(raw_joints: Dict[str, float]) -> Dict[str, float]:
        return {
            name: float(value)
            for name, value in raw_joints.items()
            if name != "null" and isinstance(value, (int, float))
        }

    def _calibrate_link_map(self) -> Tuple[Dict[int, int], Dict[int, np.ndarray]]:
        _, link_data_ref, _ = self.robot.generate_pose_data(
            self.ref_joints,
            point_cloud_samples=1,
            convert_to_y_up=self.convert_to_y_up,
        )

        mj_keys = sorted(link_data_ref.keys())
        if len(mj_keys) < len(self.TRAINING_LINK_IDS):
            raise RuntimeError(
                f"Expected at least {len(self.TRAINING_LINK_IDS)} MuJoCo links, got {len(mj_keys)}"
            )

        # MuJoCo body order maps to training link ids 1..13 in traversal order.
        mj_to_training = {
            mj_key: training_id
            for training_id, mj_key in zip(self.TRAINING_LINK_IDS, mj_keys)
        }
        ref_mj_positions = {
            mj_key: link_data_ref[mj_key]["pos"].numpy()
            for mj_key in mj_keys
        }
        return mj_to_training, ref_mj_positions

    def _assign_keypoints_to_links(self) -> List[int]:
        assignments: List[int] = []
        ref_positions = self.ref_keypoints.numpy()
        link_ids = np.array(self.TRAINING_LINK_IDS, dtype=np.int64)
        link_positions = np.stack(
            [self.ref_link_positions[link_id] for link_id in self.TRAINING_LINK_IDS],
            axis=0,
        )

        for keypoint_idx in range(self.num_keypoints):
            distances = np.linalg.norm(link_positions - ref_positions[keypoint_idx], axis=1)
            nearest = int(link_ids[int(np.argmin(distances))])
            assignments.append(nearest)
        return assignments

    def _training_link_position_from_mj(
        self,
        mj_key: int,
        current_link_data: Dict[int, Dict],
    ) -> np.ndarray:
        training_link_id = self.mj_to_training_link[mj_key]
        ref_training_pos = self.ref_link_positions[training_link_id]
        ref_mj_pos = self.ref_mj_link_positions[mj_key]
        curr_mj_pos = current_link_data[mj_key]["pos"]
        if isinstance(curr_mj_pos, torch.Tensor):
            curr_mj_pos = curr_mj_pos.numpy()
        return ref_training_pos + (curr_mj_pos - ref_mj_pos)

    def compute_keypoints(self, joint_values: Dict[str, float]) -> torch.Tensor:
        _, current_link_data, _ = self.robot.generate_pose_data(
            joint_values,
            point_cloud_samples=1,
            convert_to_y_up=self.convert_to_y_up,
        )

        current_training_link_positions = {
            self.mj_to_training_link[mj_key]: self._training_link_position_from_mj(
                mj_key, current_link_data
            )
            for mj_key in self.mj_to_training_link
        }

        keypoints = []
        ref_positions = self.ref_keypoints.numpy()
        for keypoint_idx, link_id in enumerate(self.keypoint_link_ids):
            ref_link_pos = self.ref_link_positions[link_id]
            curr_link_pos = current_training_link_positions[link_id]
            keypoints.append(ref_positions[keypoint_idx] + (curr_link_pos - ref_link_pos))

        return torch.from_numpy(np.stack(keypoints, axis=0)).float()

    def build_pose_record(
        self,
        joint_values: Dict[str, float],
        link_data: Dict[int, Dict],
        keypoints: torch.Tensor,
    ) -> Dict:
        joints = {"null": 0.0}
        joints.update({name: float(value) for name, value in joint_values.items()})
        return {
            "joints": joints,
            "fk_joints": link_data,
            "keypoints": keypoints,
        }
