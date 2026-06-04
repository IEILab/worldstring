import math
import torch
import torch.nn as nn
from typing import *
from modeling.full_attn import scaled_dot_product_attention

class FeedForwardNet(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)

class LayerNorm32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type(x.dtype)
    
class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        attention: nn.Module,
        mlp_ratio: float = 4.0,
        ln_affine: bool = False,
    ):
        super().__init__()
        self.norm_q = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm_kv = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        
        self.attn = attention
        self.mlp = FeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
        )

    def forward(self, x_query: torch.Tensor, x_context: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(x_query)
        kv = self.norm_kv(x_context)
        attn_output = self.attn(q, kv)
        x = x_query + attn_output
        mlp_output = self.mlp(self.norm2(x))
        x = x + mlp_output
        return x

class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        attention: nn.Module,
        mlp_ratio: float = 4.0,
        ln_affine: bool = False,
    ):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.attn = attention
        self.mlp = FeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = self.attn(h)
        x = x + h
        h = self.norm2(x)
        h = self.mlp(h)
        x = x + h
        return x

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: Tuple[int, int, int],
        num_heads: int,
        type: Literal["q->q", "qk->q", "qkv->q"] = "q->q",
        qkv_bias: bool = True,
        tau: float = 0.01,
    ):
        super().__init__()
        assert channels[0] % num_heads == 0
        assert channels[1] % num_heads == 0
        assert channels[2] % num_heads == 0
        assert type in ["q->q", "qk->q", "qkv->q"], f"Invalid attention type: {type}"
        
        q_channels, k_channels, v_channels = channels
        self.head_dim = channels[0] // num_heads
        self.num_heads = num_heads
        self._type = type

        if self._type == "q->q":
            self.to_qkv = nn.Linear(q_channels, q_channels * 3, bias=qkv_bias)
        elif self._type == "qk->q":
            self.to_q = nn.Linear(q_channels, q_channels, bias=qkv_bias)
            self.to_kv = nn.Linear(k_channels, k_channels * 2, bias=qkv_bias)
        elif self._type == "qkv->q":
            self.to_q = nn.Linear(q_channels, q_channels, bias=qkv_bias)
            self.to_k = nn.Linear(k_channels, k_channels, bias=qkv_bias)
            self.to_v = nn.Linear(v_channels, v_channels, bias=qkv_bias)
            
        self.to_out = nn.Linear(channels[0], channels[0])
        self.scale = (1.0 / tau) * (1.0 / math.sqrt(k_channels))
    
    def forward(self, q: torch.Tensor, k: Optional[torch.Tensor] = None, v: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, C = q.shape
        if self._type == "q->q":
            qkv = self.to_qkv(q)
            qkv = qkv.reshape(B, L, 3, self.num_heads, -1)
            h = scaled_dot_product_attention(qkv, scale=self.scale)
        elif self._type == "qk->q":
            Lkv = k.shape[1]
            q_proj = self.to_q(q)
            kv = self.to_kv(k)
            q_proj = q_proj.reshape(B, L, self.num_heads, -1)
            kv = kv.reshape(B, Lkv, 2, self.num_heads, -1)
            h = scaled_dot_product_attention(q_proj, kv, scale=self.scale)
        elif self._type == "qkv->q":
            Lk = k.shape[1]
            Lv = v.shape[1]
            q_proj = self.to_q(q)
            k_proj = self.to_k(k)
            v_proj = self.to_v(v)
            q_proj = q_proj.reshape(B, L, self.num_heads, -1)
            k_proj = k_proj.reshape(B, Lk, 1, self.num_heads, -1)
            v_proj = v_proj.reshape(B, Lv, 1, self.num_heads, -1)
            h = scaled_dot_product_attention(q_proj, k_proj, v_proj, scale=self.scale)
            
        h = h.reshape(B, L, -1)
        h = self.to_out(h)
        return h