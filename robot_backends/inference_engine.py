from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import ConfigObject, load_config
from dataset.keypoint_dataset import VisualGridDataset
from modeling.awr_keypoint_p2 import PolytopeModel


class InferenceEngine:
    def __init__(
        self,
        model_run_dir: str,
        checkpoint_name: str,
        pose_output_dir: str,
        visual_voxel_size_override: Optional[int] = None,
    ) -> None:
        self.pose_output_dir = pose_output_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        config_path = os.path.join(model_run_dir, "config.yaml")
        checkpoint_path = os.path.join(model_run_dir, checkpoint_name)
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")

        config_dict = load_config(config_path)
        self.config = ConfigObject(config_dict)
        self.config.data.data_root = pose_output_dir
        if visual_voxel_size_override is not None:
            self.config.data.visual_voxel_size = visual_voxel_size_override

        init_factor = self.config.data.train_voxel_size / self.config.data.init_voxel_size
        init_voxel = torch.randint(0, self.config.data.init_voxel_size, (self.config.model.pos_dim, 3))
        init_voxel = init_voxel * init_factor

        self.model = PolytopeModel(
            init_voxel,
            self.config.model.hidden_dim,
            tau=self.config.model.temperature,
            node_attn_layers=self.config.model.node_attn_layers,
            joint_attn_layers=self.config.model.joint_attn_layers,
            voxel_attn_layers=self.config.model.voxel_attn_layers,
        )
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        print(f"[InferenceEngine] Loaded {checkpoint_path} on {self.device}")

    def run(
        self,
        postprocess: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> np.ndarray:
        visual_voxel_size = self.config.data.visual_voxel_size
        train_voxel_size = self.config.data.train_voxel_size
        scale_factor = train_voxel_size / visual_voxel_size

        visual_grid = VisualGridDataset(
            self.config,
            visual_voxel_size,
            sample_batch=self.config.pipeline.visual_sample_size,
            gt_size=train_voxel_size,
        )
        visual_loader = DataLoader(visual_grid, batch_size=1, num_workers=0, shuffle=False)

        visual_voxel = torch.zeros(
            (visual_voxel_size, visual_voxel_size, visual_voxel_size),
            device=self.device,
        ).long()
        autocast_device = "cuda" if self.device == "cuda" else "cpu"
        with torch.no_grad():
            for sample_points, sample_joints in visual_loader:
                sample_points = sample_points.to(self.device)
                sample_joints = sample_joints.to(self.device)

                with torch.autocast(device_type=autocast_device, dtype=torch.bfloat16):
                    sample_points_emb = self.model.pos_enc(sample_points.float())
                    pred_logits = self.model(sample_points_emb, sample_joints)

                pred_logits = pred_logits.float()
                predicted = pred_logits.argmax(dim=-1)[0]

                x, y, z = (sample_points[0] / scale_factor).T.long().clamp(0, visual_voxel_size - 1)
                visual_voxel[x, y, z] = predicted

        visual_indices = (visual_voxel == 1).nonzero(as_tuple=False).cpu().numpy()
        scaled_indices = (visual_indices + 0.5) / visual_voxel_size - 0.5
        points = scaled_indices.astype(np.float32)
        if postprocess is not None:
            points = postprocess(points)
        return points
