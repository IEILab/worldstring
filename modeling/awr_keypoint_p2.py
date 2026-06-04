import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling.transformers import MultiHeadAttention, SelfAttentionBlock, CrossAttentionBlock
from modeling.position import AbsolutePositionEmbedder


class PolytopeModel(nn.Module):
    def __init__(self, graph, feature_dim, 
                 tau = 0.01,
                 num_heads = 1, 
                 node_attn_layers = 3,
                 joint_attn_layers = 1,
                 voxel_attn_layers = 1,):
        super().__init__()
        self.pos_enc = AbsolutePositionEmbedder(feature_dim, 3)
        self.register_buffer('node_coords', graph) # NOTE: Necessary to have a fixed node coordinates

        self.joint_offset = nn.Embedding(256, feature_dim)# NOTE: Necessary to learn an offset
        self.node_offset = nn.Parameter(torch.randn(graph.shape[0], feature_dim)) # NOTE: Necessary to learn an offset

        self.pos_proj = nn.Linear(feature_dim, feature_dim, bias=False) # NOTE: Necessary to learn a positional embedding projection
        self.joint_proj_l1 = nn.Linear(16, feature_dim)
        self.joint_proj_l2 = nn.Linear(feature_dim, feature_dim)
        
        # NOTE: Necessary to initialize the positional projection close to identity, slight help
        nn.init.eye_(self.pos_proj.weight)
        self.pos_proj.weight.data += 0.01 * torch.randn_like(self.pos_proj.weight)

        self.feature_dim = feature_dim
        self.tau = tau
        self.ntl = node_attn_layers
        self.jtl = joint_attn_layers
        self.vtl = voxel_attn_layers
        
        for i in range(node_attn_layers): # 2 would be enough good
            node_attn = MultiHeadAttention((feature_dim, feature_dim, feature_dim), num_heads, "q->q", tau=tau)
            setattr(self, f"node_attn_{i}", SelfAttentionBlock(feature_dim, node_attn))

        for i in range(joint_attn_layers): # 2 would be enough good
            joint_attn = MultiHeadAttention((feature_dim, feature_dim, feature_dim), num_heads, "qk->q", tau=tau)
            setattr(self, f"transform_attn_{i}", CrossAttentionBlock(feature_dim, joint_attn))

        for i in range(voxel_attn_layers): # 2 would be enough good
            spatial_attn = MultiHeadAttention((feature_dim, feature_dim, feature_dim), num_heads, "qk->q", tau=tau)
            setattr(self, f"voxel_attn_{i}", CrossAttentionBlock(feature_dim, spatial_attn))
        
        self.output_proj = nn.Linear(feature_dim, 2)

    def forward(self, s: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, 'node_pos'):
            node_pos = self.pos_enc(self.node_coords)
            self.node_pos = node_pos

        joint_offset = self.joint_offset.weight.unsqueeze(0)

        joint_pos = self.pos_enc(j) @ self.pos_proj.weight
        nt = joint_offset.shape[1]
        joint_pos = F.interpolate(joint_pos.transpose(1, 2), size=nt, mode='nearest').transpose(1, 2)
        joint_pos = joint_offset + joint_pos

        # bt, _nt, _ = t.shape
        # t = self.joint_proj_l1(t).reshape(bt, _nt, self.feature_dim)
        # t = self.joint_proj_l2(t)
        # t = F.interpolate(t.transpose(1, 2), size=nt, mode='nearest').transpose(1, 2)
        # t = t + joint_pos
        # t = joint_pos
        t = joint_pos
        bt, _nt, _ = t.shape
        
        x = self.node_offset + self.node_pos @ self.pos_proj.weight
        x = x.unsqueeze(0).repeat(bt, 1, 1) # Add batch dimension -> (1, N_nodes, C)
        
        s = s @ self.pos_proj.weight

        # prepare learnable position for each joint
        for i in range(self.jtl):
            transform_attn = getattr(self, f"transform_attn_{i}")
            x = transform_attn(x, t)
                
        # self attention for node position
        for i in range(self.ntl):
            node_attn = getattr(self, f"node_attn_{i}")
            x = node_attn(x)
        
        # cross attention for voxel value
        for i in range(self.vtl):
            voxel_attn = getattr(self, f"voxel_attn_{i}")
            s = voxel_attn(s, x)

        s = self.output_proj(s)
        return s