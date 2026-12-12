"""CVPR 2019 spatial and channel interaction blocks."""
import torch
from torch import nn
from torch.nn import functional as F

class SpatialInteraction(nn.Module):
    def __init__(self, height, width, sigma_x, sigma_y):
        super().__init__()
        self.shape = (height, width)
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        coordinates = torch.stack((x.flatten() / sigma_x, y.flatten() / sigma_y), dim=1)
        delta = coordinates[:, None] - coordinates[None, :]
        location = (-0.5 * delta.square().sum(dim=-1)).softmax(dim=-1)
        self.register_buffer("location", location, persistent=False)

    def forward(self, features):
        if features.shape[-2:] != self.shape:
            raise ValueError(f"Expected feature map {self.shape}, got {features.shape[-2:]}")
        flat = features.flatten(2)
        appearance = flat.transpose(1, 2).bmm(flat).softmax(dim=-1)
        for size in (2, 3):
            # Pad even patches with their extra row and column on the bottom and right.
            before = (size - 1) // 2
            after = size - 1 - before
            patches = F.unfold(F.pad(features, (before, after, before, after)), size)
            appearance = appearance * patches.transpose(1, 2).bmm(patches).softmax(dim=-1)
        appearance = appearance.softmax(dim=-1)
        relation = (appearance * self.location).softmax(dim=-1)
        return flat.bmm(relation.transpose(1, 2)).reshape_as(features)


class ChannelInteraction(nn.Module):
    def forward(self, features):
        flat = features.flatten(2)
        relation = flat.bmm(flat.transpose(1, 2)).softmax(dim=-1)
        return relation.bmm(flat).reshape_as(features)


class IABlock(nn.Module):
    def __init__(self, channels, height, width, sigma_x, sigma_y):
        super().__init__()
        self.spatial = SpatialInteraction(height, width, sigma_x, sigma_y)
        self.channel = ChannelInteraction()
        self.spatial_bn = nn.BatchNorm2d(channels)
        self.channel_bn = nn.BatchNorm2d(channels)
        for norm in (self.spatial_bn, self.channel_bn):
            nn.init.zeros_(norm.weight)
            nn.init.zeros_(norm.bias)

    def forward(self, features):
        features = features + self.spatial_bn(self.spatial(features))
        return features + self.channel_bn(self.channel(features))
