"""Masked event fusion shared by detector and branch-specific heads."""
import torch
from torch import nn
from torch.nn import functional as F


class EventFusion(nn.Module):
    def __init__(self, event_channels, channels, mode="add", kernel_size=3,
                 use_difference=False, gate_init=0.0, enabled=True,
                 num_heads=4, attention_window=None):
        super().__init__()
        if mode not in ("add", "film", "concat", "cross_attn"):
            raise ValueError("mode must be add, film, concat or cross_attn")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be positive and odd")
        self.mode, self.use_difference, self.enabled = mode, use_difference, enabled
        self.norm = nn.LayerNorm(event_channels)
        self.temporal = nn.Conv1d(event_channels, event_channels, kernel_size,
                                  padding=kernel_size // 2, groups=event_channels)
        self.project = nn.Conv1d(event_channels, channels * (2 if mode == "film" else 1), 1)
        if mode == "concat":
            self.mix = nn.Conv1d(2 * channels, channels, 1)
        if mode == "cross_attn":
            if num_heads < 1 or channels % num_heads:
                raise ValueError("channels must be divisible by num_heads")
            if attention_window is not None and attention_window < 0:
                raise ValueError("attention_window must be nonnegative or None")
            self.num_heads, self.attention_window = num_heads, attention_window
            self.query = nn.Conv1d(channels, channels, 1)
            self.key = nn.Conv1d(channels, channels, 1)
            self.value = nn.Conv1d(channels, channels, 1)
            self.attention_out = nn.Conv1d(channels, channels, 1)
        # Bias suffix is deliberate: inherited ActionFormer optimizer excludes decay.
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, patch, event, event_mask, mask):
        if not self.enabled:
            return patch
        event_mask = event_mask.bool()
        event = self.norm(event.transpose(1, 2)).transpose(1, 2)
        event = event * event_mask[:, None]
        if self.use_difference:
            valid = event_mask[:, 1:] & event_mask[:, :-1]
            event = F.pad((event[:, :, 1:] - event[:, :, :-1]) * valid[:, None], (1, 0))
        event = F.gelu(self.temporal(event)) * event_mask[:, None]
        event = self.project(event) * event_mask[:, None]
        if self.mode == "cross_attn":
            residual = self._cross_attention(patch, event, event_mask)
            return (patch + self.gate_bias * residual) * mask[:, None].to(patch.dtype)
        event = F.interpolate(event, size=patch.shape[-1], mode="nearest")
        valid = F.interpolate(event_mask[:, None].float(), size=patch.shape[-1], mode="nearest")
        event = event * valid
        if self.mode == "film":
            scale, bias = event.chunk(2, 1)
            residual = torch.tanh(scale) * patch + bias
        elif self.mode == "concat":
            residual = self.mix(torch.cat((patch, event), 1)) * valid
        else:
            residual = event
        return (patch + self.gate_bias * residual) * mask[:, None].to(patch.dtype)

    def _cross_attention(self, patch, event, event_mask):
        """Patch queries select clip E values; optional window is in clip units."""
        b, c, t = patch.shape
        n, heads = event.shape[-1], self.num_heads
        q = self.query(patch).reshape(b, heads, c // heads, t).transpose(-1, -2)
        k = self.key(event).reshape(b, heads, c // heads, n)
        v = self.value(event).reshape(b, heads, c // heads, n).transpose(-1, -2)
        allowed = event_mask[:, None, None, :].expand(b, 1, t, n)
        if self.attention_window is not None:
            query_clip = torch.arange(t, device=patch.device) * n // t
            distance = (query_clip[:, None] - torch.arange(n, device=patch.device)).abs()
            allowed = allowed & (distance[None, None] <= self.attention_window)
        scores = (q @ k) * (c // heads) ** -0.5
        scores = scores.masked_fill(~allowed, -torch.finfo(scores.dtype).max)
        # Multiplication after softmax also makes fully masked rows safe.
        weights = scores.softmax(-1) * allowed
        output = (weights @ v).transpose(-1, -2).reshape(b, c, t)
        output = self.attention_out(output)
        return output * allowed.any(-1).to(output.dtype)
