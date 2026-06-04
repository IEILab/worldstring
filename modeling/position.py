import torch
import torch.nn as nn

class AbsolutePositionEmbedder(nn.Module):
    def __init__(self, channels: int, in_channels: int = 3):
        super().__init__()
        self.channels = channels
        self.in_channels = in_channels
        self.freq_dim = channels // in_channels // 2
        self.register_buffer('freqs', torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim)
        self.freqs = 1.0 / (10000 ** self.freqs)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        D = original_shape[-1]        
        assert D == self.in_channels, "Input dimension must match number of input channels"
            
        out = x.unsqueeze(-1) * self.freqs
        embed = torch.cat([torch.sin(out), torch.cos(out)], dim=-1)
        shape_prefix = original_shape[:-1]
        embed = embed.reshape(*shape_prefix, -1)
        if embed.shape[-1] < self.channels:
            padding_shape = (*shape_prefix, self.channels - embed.shape[-1])
            padding = torch.zeros(padding_shape, device=embed.device, dtype=embed.dtype)
            embed = torch.cat([embed, padding], dim=-1)
            
        return embed

# class AbsolutePositionEmbedder(nn.Module):
#     def __init__(self, channels: int, in_channels: int = 3):
#         super().__init__()
#         self.channels = channels
#         self.in_channels = in_channels
#         self.freq_dim = channels // in_channels // 2
#         self.register_buffer('freqs', torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim)
#         self.freqs = 1.0 / (10000 ** self.freqs)
        
#     def _sin_cos_embedding(self, x: torch.Tensor) -> torch.Tensor:
#         out = torch.outer(x, self.freqs)
#         out = torch.cat([torch.sin(out), torch.cos(out)], dim=-1)
#         return out

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         N, D = x.shape
#         assert D == self.in_channels, "Input dimension must match number of input channels"
#         embed = self._sin_cos_embedding(x.reshape(-1))
#         embed = embed.reshape(N, -1)
#         if embed.shape[1] < self.channels:
#             embed = torch.cat([embed, torch.zeros(N, self.channels - embed.shape[1], device=embed.device)], dim=-1)
#         return embed