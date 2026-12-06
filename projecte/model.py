"""The deep network of Step 2: a small 1D CNN (Step 5B).

Input 1: the 10 difference curves of a window as 10 channels, 1,000 marks long.
         The filters slide along the voltage axis.
Input 2: 15 extra numbers (10 capacity values + 5 physics numbers). They are
         joined to the curve features just before the final layers
         (default named in the Step 5B prompt; OPEN QUESTION).
Output:  one number, the scaled remaining cycles.

All sizes below are untuned judgement values, kept small because there are
only 83 cells.
"""
import torch
from torch import nn

from .data import N_CURVES, N_EXTRA


class CurveCNN(nn.Module):
    def __init__(self, n_curves=N_CURVES, n_extra=N_EXTRA, hidden=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_curves, 16, kernel_size=9, stride=4, padding=4), nn.ReLU(),   # 1000 -> 250
            nn.Conv1d(16, 32, kernel_size=7, stride=4, padding=3), nn.ReLU(),         # 250 -> 63
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),         # 63 -> 32
            nn.AdaptiveAvgPool1d(4),                                                  # 4 voltage regions
            nn.Flatten(),                                                             # 32 * 4 = 128
        )
        self.head = nn.Sequential(nn.Linear(32 * 4 + n_extra, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, curves, extra):
        return self.head(torch.cat([self.features(curves), extra], dim=1)).squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
