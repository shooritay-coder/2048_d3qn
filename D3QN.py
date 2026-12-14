import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

class D3QNModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_2x2 = nn.Sequential(
            nn.Conv2d(16, 64, 2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 2),
            nn.ReLU()
        )

        # Path B: 1x4 (Horizontal Lanes / Monotonicity)
        self.conv_row = nn.Sequential(
            nn.Conv2d(16, 64, (1, 4)),
            nn.ReLU()
        )

        # Path C: 4x1 (Vertical Lanes / Monotonicity)
        self.conv_col = nn.Sequential(
            nn.Conv2d(16, 64, (4, 1)),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(1027, 256),
            nn.ReLU()
        )

        self.value = nn.Linear(256, 1)
        self.adv = nn.Linear(256, 4)

    def forward(self, x):
        out_2x2 = self.conv_2x2(x).reshape(x.size(0), -1)
        out_row = self.conv_row(x).reshape(x.size(0), -1)
        out_col = self.conv_col(x).reshape(x.size(0), -1)

        conv_x = torch.cat([out_2x2, out_row, out_col], dim=1)
        B = x.size(0)
        tile_indices = torch.argmax(x, dim=1)
        board_sum = tile_indices.sum(dim=(1, 2)).float().unsqueeze(1)
        empty = (x.sum(dim=1) == 0).float().sum(dim=(1, 2)).unsqueeze(1)
        tile_indices = torch.argmax(x, dim=1)  # 0..15
        max_tile = tile_indices.amax(dim=(1, 2)).float().unsqueeze(1)
        board_sum = x.sum(dim=(1, 2, 3)).unsqueeze(1)
        max_tile = max_tile / 11.0
        empty = empty / 16.0
        board_sum = board_sum / 176.0
        global_feats = torch.cat([max_tile, empty, board_sum], dim=1)
        x = torch.cat([conv_x, global_feats], dim=1)
        x = self.fc(x)

        value = self.value(x)
        adv = self.adv(x)

        return value + adv - adv.mean(dim=1, keepdim=True)
