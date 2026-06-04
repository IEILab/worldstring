import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional
import glob
import os

def fast_load_voxel_and_joints(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loads a pre-processed data file."""
    data = torch.load(path, weights_only=True)
    return data

class VisualGridDataset(Dataset):

    def __init__(
        self,
        cfg,
        sample_size: int,
        sample_batch: int = 2048,
        gt_size: int = 1024,
        seed: Optional[int] = 42,
    ):

        super().__init__()

        x = torch.arange(sample_size)
        y = torch.arange(sample_size)
        z = torch.arange(sample_size)
        gx, gy, gz = torch.meshgrid(x, y, z, indexing="ij")
        self.grid = torch.stack((gx, gy, gz), dim=-1).view(-1, 3)  # (N, 3)

        self.sample_batch = int(sample_batch)
        self.num_points   = self.grid.shape[0]
        self.num_batches  = (self.num_points + self.sample_batch - 1) // self.sample_batch
        self.sample_size = sample_size
        self.gt_size = gt_size
        self.scale = gt_size // sample_size

        pt_paths = sorted(glob.glob(os.path.join(cfg.data.data_root, "*.da")))
        preferred = os.path.join(cfg.data.data_root, "pose_current.da")
        if os.path.exists(preferred):
            pt_paths = [preferred]
        else:
            pt_paths = [
                path for path in pt_paths
                if "keypoints" in torch.load(path, weights_only=True)
            ]
        if not pt_paths:
            raise FileNotFoundError(
                f"No pose files with keypoints found in {cfg.data.data_root}"
            )
        self.file_paths = pt_paths
        self.iter_pos_id = 0
        self.next_pose()

    def __len__(self) -> int:
        return self.num_batches
    
    def size(self) -> int:
        return len(self.file_paths)
    
    def next_pose(self):
        path = self.file_paths[self.iter_pos_id]
        data = fast_load_voxel_and_joints(path)
        joint_pos = ((data['keypoints'] + 0.5) * self.sample_size).long()
        self.joint_pos = joint_pos * self.scale
        self.iter_pos_id += 1

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = index * self.sample_batch
        end   = min(start + self.sample_batch, self.num_points)
        grid_batch = (self.grid[start:end] * self.scale).long()
        return grid_batch, self.joint_pos
